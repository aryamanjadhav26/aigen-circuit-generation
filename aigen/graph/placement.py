"""Set-valued placement loss (E079): reference gates the corrupted state does not pin to a cell may land in any
cell of their layer.

Today a reference gate sits in one random cell of its layer and the loss asks exactly that cell to become it,
although the network has no position input within a layer and so cannot tell the cells apart. Here, per example
and after the corruption is drawn:

1. A reference gate is *anchored* if either of its two wires in the state equals one of its reference fan-ins (the
   corruption kept it, or redrew the same value, which the network cannot tell apart; slots are an unordered
   pair), or such a wire of a reference gate, or an output pointer equal to its reference value, points at its cell.
   Anchored gates keep their cell. Kept wires only ever point at anchored cells or inputs, so the anchored set is
   closed downwards along kept wires.
2. Layers are processed bottom-up. In each layer the unanchored reference gates and every existing cell not
   holding an anchored gate (free cells included) form an assignment problem. The cost of gate ``g`` in cell
   ``c`` is the swap-invariant negative log-likelihood of ``c``'s two slot distributions for ``g``'s fan-in pair,
   with the fan-ins written in the frame already fixed for lower layers. It is solved exactly (Hungarian; at most
   W x W), with no gradient through the assignment.
3. Fan-ins of higher gates and output pointers that read a moved gate are relabelled to its new cell.

The loss is then the ordinary ``flow.wire_loss`` at the matched assignment: cells that receive no gate carry no
loss, as free cells do today. With every gate anchored this is today's loss; with none anchored it is a pure set
loss. No position labels and no sorted order are involved.
"""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from .flow import masked_logits
from .grid import GridSpec


def anchored_cells(spec: GridSpec, x1: np.ndarray, xt: np.ndarray, target_on: np.ndarray) -> np.ndarray:
    """(LW,) bool for one example: reference cells the state pins (rule 1 above). ``x1`` is the reference (free
    cells hold anything), ``xt`` the corrupted state, ``target_on`` (LW,) the cells holding a reference gate."""
    g = spec.grid
    n, LW = g.n, spec.LW
    a, b = x1[0:2 * LW:2], x1[1:2 * LW:2]
    sa, sb = xt[0:2 * LW:2], xt[1:2 * LW:2]
    ka = target_on & ((sa == a) | (sa == b))                 # state slot a shows one of the reference fan-ins
    kb = target_on & ((sb == a) | (sb == b))
    anch = ka | kb
    pointers = list(sa[ka]) + list(sb[kb]) + [int(v) for v in xt[2 * LW:][xt[2 * LW:] == x1[2 * LW:]]]
    for lit in pointers:                                     # what a kept wire reads is pinned too
        e = (int(lit) >> 1) - 1 - n
        if 0 <= e < LW and target_on[e]:
            anch[e] = True
    return anch


def assign_example(spec: GridSpec, nll_a: np.ndarray, nll_b: np.ndarray, x1: np.ndarray, xt: np.ndarray,
                   target_on: np.ndarray, cell_on: np.ndarray):
    """One example. ``nll_a`` / ``nll_b`` (LW, C): -log p of every candidate for slot a / b of every cell.
    Returns (x1 relabelled (V,), target_on (LW,), stats dict)."""
    g = spec.grid
    n, L, W, LW = g.n, g.L, g.W, spec.LW
    anch = anchored_cells(spec, x1, xt, target_on)
    where = np.arange(LW)                                # old cell -> new cell of the gate that sat there

    def remap(lit):
        node = int(lit) >> 1
        e = node - 1 - n
        if 0 <= e < LW:
            node = 1 + n + int(where[e])
        return 2 * node + (int(lit) & 1)

    new_x = x1.copy()
    new_on = np.zeros(LW, dtype=bool)
    gates, moved = 0, 0
    for l in range(L):
        cells = np.arange(l * W, (l + 1) * W)
        ref = cells[target_on[cells]]
        if not len(ref):
            continue
        gates += len(ref)
        fixed = ref[anch[ref]]
        free_g = ref[~anch[ref]]
        for c in fixed:                                  # anchored: same cell, fan-ins in the new frame
            new_x[2 * c], new_x[2 * c + 1] = remap(x1[2 * c]), remap(x1[2 * c + 1])
            new_on[c] = True
        if not len(free_g):
            continue
        avail = cells[cell_on[cells] & ~np.isin(cells, fixed)]
        fa = np.array([remap(x1[2 * c]) for c in free_g])
        fb = np.array([remap(x1[2 * c + 1]) for c in free_g])
        # cost[g, c]: better slot order of gate g's fan-ins in cell c
        straight = nll_a[avail][:, fa].T + nll_b[avail][:, fb].T
        swapped = nll_a[avail][:, fb].T + nll_b[avail][:, fa].T
        cost = np.minimum(straight, swapped)
        r, c = linear_sum_assignment(cost)
        for gi, ci in zip(r, c):
            src, dst = int(free_g[gi]), int(avail[ci])
            where[src] = dst
            moved += int(src != dst)
            new_x[2 * dst], new_x[2 * dst + 1] = fa[gi], fb[gi]
            new_on[dst] = True
    for j in range(g.m):
        v = 2 * LW + j
        new_x[v] = remap(x1[v])
    unanch = int((target_on & ~anch).sum())
    return new_x, new_on, {"gates": gates, "anchored": int((target_on & anch).sum()), "unanchored": unanch,
                           "moved": moved}


def set_placement_targets(spec: GridSpec, logits: torch.Tensor, allowed: torch.Tensor, x1: torch.Tensor,
                          xt: torch.Tensor, target_on: torch.Tensor, cell_on: torch.Tensor):
    """Batch version: (x1', target_on' (B, L, W), info). ``x1`` holds the references with free cells filled,
    ``target_on`` (B, L, W) marks reference cells. The assignment uses the detached log-probabilities."""
    t0 = time.perf_counter()
    LW, B = spec.LW, x1.shape[0]
    with torch.no_grad():
        nll = -F.log_softmax(masked_logits(logits.detach(), allowed), -1)
        nll = nll.clamp(max=1e6).cpu().numpy()                     # illegal candidates: large, finite
    X1, XT = x1.cpu().numpy(), xt.cpu().numpy()
    TO, CO = target_on.reshape(B, LW).cpu().numpy(), cell_on.reshape(B, LW).cpu().numpy()
    out_x, out_on = X1.copy(), np.zeros_like(TO)
    tot = {"gates": 0, "anchored": 0, "unanchored": 0, "moved": 0}
    for i in range(B):
        out_x[i], out_on[i], st = assign_example(spec, nll[i, 0:2 * LW:2], nll[i, 1:2 * LW:2], X1[i], XT[i], TO[i], CO[i])
        for k in tot:
            tot[k] += st[k]
    info = {"anchored_share": tot["anchored"] / max(tot["gates"], 1),
            "moved_share": tot["moved"] / max(tot["unanchored"], 1),
            "assignment_ms": 1000.0 * (time.perf_counter() - t0)}
    return (torch.from_numpy(out_x).to(x1.device), torch.from_numpy(out_on).to(x1.device).reshape(target_on.shape),
            info)
