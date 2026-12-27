"""Batched grid state for the whole-graph generator.

Indexing follows ``aigen.layered.Grid``: node 0 is constant FALSE, nodes 1..n are the
inputs (layer 0), node ``1+n+(l-1)*W+w`` is cell w of layer l, and the m output nodes
come last. Variables are the two fan-in slots of every cell (cell-major), then one
pointer per output. A candidate value is ``2*node + polarity`` for a source node, or
``NULL = 2*num_src`` (the cell is unused).

Two grid modes:

* ``shape``  — the reference's depth and per-layer gate counts are given (the prior
  project's controlled setup). Layer l has exactly w_l existing cells, all used. With
  ``prev_rule`` slot a must come from layer l-1 and slot b from any lower layer.
* ``budget`` — only a depth budget Lb is given. Every cell in layers <= Lb exists and may
  be NULL; both slots may come from any lower layer. Depth <= Lb by construction.
* ``full``   — as ``budget``, but an existing cell can never be NULL: every cell computes
  something, and gates the output does not read are pruned after decoding. A rewire can
  therefore reach any cell as a real function. Cells without a reference gate ("free" cells)
  hold noise in training and carry no loss.

Gate slots never take the constant (an AND with 0 is 0). Outputs may point anywhere,
including the constant. Cells that do not exist hold NULL and are not variables.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch

from ..aig import pi_tables
from ..layered import Grid

SHAPE, BUDGET, FULL = "shape", "budget", "full"
RANDOM, SORTED = "random", "sorted"            # how a reference's gates are placed within a layer

# Compute accounting (docs/evaluation.md): every exact simulation of a grid state, and every
# single-wire edit scored by ``rewire_gains``, is counted here so sampling and search can report
# the work they did. ``uncounted()`` excludes analysis-only work (e.g. the stop-on-match trace).
COUNTS = {"sim_states": 0, "gain_states": 0, "gain_candidates": 0}
_COUNTING = [True]


class uncounted:
    def __enter__(self):
        self.prev = _COUNTING[0]
        _COUNTING[0] = False

    def __exit__(self, *exc):
        _COUNTING[0] = self.prev
        return False


def count_snapshot() -> dict:
    return dict(COUNTS)


def count_since(snap: dict) -> dict:
    return {k: COUNTS[k] - snap.get(k, 0) for k in COUNTS}


# edge class from the pointers of node i to node j: (direct count, inverted count)
_EDGE_CLASS = {(0, 0): 0, (1, 0): 1, (0, 1): 2, (2, 0): 3, (0, 2): 4, (1, 1): 5}
NUM_EDGE_CLASSES = 6


@dataclass
class GridSpec:
    """Static index tensors for one grid size, on one device."""
    grid: Grid
    var_layer: torch.Tensor     # (V,)  layer of the variable's node (L+1 for outputs)
    var_slot: torch.Tensor      # (V,)  0 / 1 for gate slots, 2 for outputs
    var_node: torch.Tensor      # (V,)
    cand_layer: torch.Tensor    # (2S,) layer of each non-NULL candidate
    cand_node: torch.Tensor     # (2S,)
    node_layer: torch.Tensor    # (N,)
    node_type: torch.Tensor     # (N,)  0 const, 1 PI, 2 cell, 3 output
    pi_cols: torch.Tensor       # (n, R) bool

    @staticmethod
    def build(grid: Grid, device) -> "GridSpec":
        g = grid
        S = g.num_src
        nl = torch.from_numpy(g.node_layer())
        cn = torch.arange(S).repeat_interleave(2)
        R = 1 << g.n
        pis = torch.zeros(g.n, R, dtype=torch.bool)
        for i, t in enumerate(pi_tables(g.n)):
            pis[i] = torch.tensor([(t >> r) & 1 for r in range(R)], dtype=torch.bool)
        t = lambda a: torch.as_tensor(a).to(device)  # noqa: E731
        return GridSpec(g, t(g.var_layer()), t(g.var_slot()), t(g.var_node()), t(nl[cn]), t(cn),
                        t(nl), t(g.node_type()), t(pis))

    @property
    def V(self) -> int:
        return self.grid.num_vars

    @property
    def C(self) -> int:
        return self.grid.num_cand

    @property
    def LW(self) -> int:
        return self.grid.L * self.grid.W


# ------------------------------------------------------------------- masks
def allowed_mask(spec: GridSpec, cell_on: torch.Tensor, mode: str, prev_rule: bool) -> torch.Tensor:
    """(B, V, C) bool. ``cell_on`` (B, L, W) says which cells exist in each example."""
    g = spec.grid
    B = cell_on.shape[0]
    n, S, m = g.n, g.num_src, g.m
    src_on = torch.cat([torch.ones(B, 1 + n, dtype=torch.bool, device=cell_on.device),
                        cell_on.reshape(B, -1)], 1)                           # (B, S)
    cand_on = src_on.repeat_interleave(2, 1)                                  # (B, 2S)
    vl, cl = spec.var_layer[:, None], spec.cand_layer[None, :]
    is_gate = (spec.var_slot < 2)[:, None]
    stat = torch.where(is_gate, (cl < vl) & (spec.cand_node[None, :] != 0), torch.ones_like(cl < vl))
    if mode == SHAPE and prev_rule:
        slot_a = (spec.var_slot == 0)[:, None]
        stat = stat & (~slot_a | (cl == vl - 1))
    var_on = torch.cat([cell_on.reshape(B, -1).repeat_interleave(2, 1),
                        torch.ones(B, m, dtype=torch.bool, device=cell_on.device)], 1)  # (B, V)
    A = stat[None] & cand_on[:, None, :] & var_on[:, :, None]
    gate_var = (spec.var_slot < 2)[None, :].expand(B, -1)
    null_ok = gate_var & (~var_on | (mode == BUDGET))
    return torch.cat([A, null_ok[:, :, None]], 2)


def uniform_sample(allowed: torch.Tensor, generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """One uniform draw from every variable's allowed set."""
    r = torch.rand(allowed.shape, device=allowed.device, generator=generator)
    return r.masked_fill(~allowed, -1.0).argmax(-1)


def fill_free_cells(spec: GridSpec, x1: torch.Tensor, allowed: torch.Tensor,
                    generator: Optional[torch.Generator] = None):
    """``full`` mode: give every free cell of the references (B, V) a uniform legal wire. Returns
    (x1, target_on (B, L, W)): target_on marks the cells that hold a reference gate."""
    g = spec.grid
    target_on = (x1[:, 0:2 * spec.LW:2] != g.null).reshape(x1.shape[0], g.L, g.W)
    return torch.where(x1 == g.null, uniform_sample(allowed, generator), x1), target_on


# -------------------------------------------------------------- simulation
def simulate(spec: GridSpec, x: torch.Tensor, cell_on: torch.Tensor, flip: Optional[torch.Tensor] = None):
    """Exact simulation of every grid state in the batch.

    Returns (cols (B, S, R) bool for every source node, outs (B, m, R) bool, used (B, LW) bool).
    A cell is used iff it exists and neither slot is NULL; unused cells read as FALSE.
    ``flip`` (B,) names one cell per state (an index into the LW cells) whose signal is
    complemented on every row before later layers read it.
    """
    g = spec.grid
    B = x.shape[0]
    if _COUNTING[0]:
        COUNTS["sim_states"] += int(B)
    n, L, W, S, m = g.n, g.L, g.W, g.num_src, g.m
    R = 1 << n
    cols = torch.zeros(B, S, R, dtype=torch.bool, device=x.device)
    cols[:, 1:1 + n] = spec.pi_cols
    used = torch.zeros(B, L * W, dtype=torch.bool, device=x.device)
    on = cell_on.reshape(B, L * W)

    def read(c):                                       # (B, k) candidates -> (B, k, R)
        node = (c >> 1).clamp(max=S - 1)
        v = cols.gather(1, node[:, :, None].expand(-1, -1, R))
        return v ^ (c & 1).bool()[:, :, None]

    for l in range(L):
        a = x[:, 2 * l * W: 2 * (l + 1) * W: 2]
        b = x[:, 2 * l * W + 1: 2 * (l + 1) * W: 2]
        u = (a != g.null) & (b != g.null) & on[:, l * W:(l + 1) * W]
        col = read(a) & read(b) & u[:, :, None]
        if flip is not None:
            col = col ^ (flip[:, None] == torch.arange(l * W, (l + 1) * W, device=x.device))[:, :, None]
        cols[:, 1 + n + l * W: 1 + n + (l + 1) * W] = col
        used[:, l * W:(l + 1) * W] = u
    outs = read(x[:, 2 * L * W:])
    return cols, outs, used


def output_cone(spec: GridSpec, x: torch.Tensor) -> torch.Tensor:
    """(B, LW) bool: cells in the structural fan-in cone of the outputs of grid states ``x`` (B, V)."""
    g = spec.grid
    B = x.shape[0]
    n, L, W, S, LW = g.n, g.L, g.W, g.num_src, g.L * g.W
    hit = torch.zeros(B, S, dtype=torch.long, device=x.device)
    outs = (x[:, 2 * LW:] >> 1).clamp(max=S - 1)
    hit.scatter_add_(1, outs, torch.ones_like(outs))
    for l in reversed(range(L)):
        lo = 1 + n + l * W
        on = hit[:, lo:lo + W] > 0                                    # (B, W) cells of layer l in the cone
        for slot in (0, 1):
            src = x[:, 2 * l * W + slot: 2 * (l + 1) * W: 2]
            real = (src != g.null) & on
            node = (src >> 1).clamp(max=S - 1)
            hit.scatter_add_(1, node, real.long())
    return hit[:, 1 + n:1 + n + LW] > 0


def diagnose(spec: GridSpec, x: torch.Tensor, cell_on: torch.Tensor, tt: torch.Tensor):
    """Per-cell diagnosis of a grid state against target ``tt`` (single output), all (B, LW, ...):

    * ``obs`` (R) rows where complementing the cell changes the output (Boolean difference);
    * ``req`` (R) the value the cell must take on those rows for the output to be right;
    * ``fix`` / ``brk`` (R) wrong / right rows that complementing the cell would flip;
    * ``rect`` () the cell's function alone can repair every wrong row of a wrong circuit.

    Unused cells have nothing to observe: their ``obs`` is all False. This is one extra
    simulation per cell, in one batch.
    """
    g = spec.grid
    if g.m != 1:
        raise ValueError("diagnose is defined for one output")
    B, n, LW = x.shape[0], g.n, g.L * g.W
    cols, outs, used = simulate(spec, x, cell_on)
    _, flipped, _ = simulate(spec, x.repeat_interleave(LW, 0), cell_on.repeat_interleave(LW, 0),
                             flip=torch.arange(LW, device=x.device).repeat(B))
    obs = (flipped[:, 0].view(B, LW, -1) ^ outs) & used[:, :, None]
    err = (outs ^ tt)                                      # (B, 1, R), read against every cell
    return {"obs": obs, "req": cols[:, 1 + n:1 + n + LW] ^ err, "fix": err & obs, "brk": ~err & obs,
            "rect": used & err.any(2) & ~(err & ~obs).any(2)}


def rewire_gains(spec: GridSpec, x: torch.Tensor, cell_on: torch.Tensor, tt: torch.Tensor):
    """Exact effect of every single-wire edit of a grid state on the output's wrong rows.

    Returns (gains (B, V, 2S) long, wrong (B,) long): ``gains[b, v, c]`` is how many fewer rows
    are wrong if variable v alone takes candidate c (negative: more wrong). It follows from
    ``diagnose``: changing a cell only matters on the rows it observes, and there the output is
    right iff the cell equals its required value. Illegal candidates, and slots of unused
    cells, hold 0.
    """
    g = spec.grid
    B, n, S, LW = x.shape[0], g.n, g.num_src, g.L * g.W
    dg = diagnose(spec, x, cell_on, tt)
    cols, outs, _ = simulate(spec, x, cell_on)
    R = cols.shape[-1]
    err = outs ^ tt
    cand = torch.stack([cols, ~cols], 2).reshape(B, 2 * S, R)

    def read(c):                                       # (B, LW) candidates -> (B, LW, R)
        v = cols.gather(1, (c >> 1).clamp(max=S - 1)[:, :, None].expand(-1, -1, R))
        return v ^ (c & 1).bool()[:, :, None]

    va, vb = read(x[:, 0:2 * LW:2]), read(x[:, 1:2 * LW:2])
    now = dg["fix"].sum(2)                             # (B, LW) wrong rows the cell can reach
    care, req = dg["obs"][:, :, None], dg["req"][:, :, None]
    gains = torch.zeros(B, g.num_vars, 2 * S, dtype=torch.long, device=x.device)
    for slot, other in ((0, vb), (1, va)):
        new = cand[:, None] & other[:, :, None]
        gains[:, slot:2 * LW:2] = now[:, :, None] - ((new ^ req) & care).sum(3)
    gains[:, 2 * LW:] = err.sum(2, keepdim=True) - (cand[:, None] ^ tt[:, :, None]).sum(3)
    legal = allowed_mask(spec, cell_on, BUDGET, False)[:, :, :2 * S]
    if _COUNTING[0]:
        COUNTS["gain_states"] += int(B)
        COUNTS["gain_candidates"] += int(legal.sum().item())
    return gains * legal, err.sum((1, 2))


def edge_classes(spec: GridSpec, x: torch.Tensor) -> torch.Tensor:
    """(B, N, N) long: how node i's current pointers hit node j (none / direct / inverted /
    double direct / double inverted / mixed)."""
    g = spec.grid
    B, V = x.shape
    N = g.num_nodes
    real = x != g.null
    row = spec.var_node[None, :].expand(B, -1)
    col = (x >> 1).clamp(max=N - 1)
    idx = (row * N + col).masked_fill(~real, 0)
    d = torch.zeros(B, N * N, dtype=torch.long, device=x.device)
    i = torch.zeros_like(d)
    d.scatter_add_(1, idx, (real & ((x & 1) == 0)).long())
    i.scatter_add_(1, idx, (real & ((x & 1) == 1)).long())
    table = torch.zeros(3, 3, dtype=torch.long, device=x.device)
    for (a, b), k in _EDGE_CLASS.items():
        table[a, b] = k
    return table[d.clamp(max=2), i.clamp(max=2)].view(B, N, N)


# ----------------------------------------------------------- references
def sorted_slots(gates: np.ndarray, layer: np.ndarray, n: int, W: int) -> np.ndarray:
    """Cell index within its layer for every gate of an ASAP-sorted reference, in the sorted
    order: layers bottom-up, gates by (function, smaller input, larger input), with the inputs
    numbered by where the lower layers ended up. The same circuit always lands on the same cells."""
    G = len(gates)
    R = 1 << n
    full = (1 << R) - 1
    cols = [0] + pi_tables(n) + [0] * G
    where = list(range(1 + n + G))                     # node -> its final node index on the grid
    slot = np.zeros(G, dtype=np.int64)
    lit = lambda l: cols[l >> 1] ^ (full if l & 1 else 0)  # noqa: E731
    for k in range(G):
        cols[1 + n + k] = lit(int(gates[k, 0])) & lit(int(gates[k, 1]))
    for l in range(1, int(layer.max()) + 1 if G else 1):
        keys = []
        for k in np.flatnonzero(layer == l):
            a, b = (2 * where[int(x) >> 1] + (int(x) & 1) for x in gates[k])
            keys.append((cols[1 + n + k], min(a, b), max(a, b), int(k)))
        for r, key in enumerate(sorted(keys)):
            slot[key[3]] = r
            where[1 + n + key[3]] = 1 + n + (l - 1) * W + r
    return slot


def encode_ref(gates: np.ndarray, layer: np.ndarray, outs: np.ndarray, grid: Grid, mode: str,
               budget: int, prev_rule: bool, rng: np.random.Generator, cell_order: str = RANDOM):
    """ASAP-sorted reference (AIGER literals, ASAP layer per gate) -> (x1 (V,), cell_on (L, W)).

    Gates sit in the layer equal to their depth (earliest placement). Within a layer the
    cells are a random permutation (cells are interchangeable), or with ``cell_order="sorted"``
    the first cells of the layer in the order of ``sorted_slots``. Returns None if the
    reference does not fit the grid or the budget.
    """
    g = grid
    n, L, W = g.n, g.L, g.W
    G = len(gates)
    D = int(layer.max()) if G else 0
    width = np.bincount(layer, minlength=L + 1) if G else np.zeros(L + 1, dtype=np.int64)
    if D > min(L, budget) or (width[1:] > W).any():
        return None
    cell_on = np.zeros((L, W), dtype=bool)
    if mode == SHAPE:
        for l in range(1, D + 1):
            cell_on[l - 1, :width[l]] = True
    else:
        cell_on[:budget] = True
    cell_of = np.zeros(G, dtype=np.int64)
    fixed = sorted_slots(gates, layer, n, W) if cell_order == SORTED else None
    for l in range(1, D + 1):
        ks = np.flatnonzero(layer == l)
        if fixed is not None:
            slots = fixed[ks]
        else:
            slots = rng.permutation(width[l]) if mode == SHAPE else rng.permutation(W)[:len(ks)]
        cell_of[ks] = 1 + n + (l - 1) * W + slots
    var_layer = np.concatenate([[0] * (1 + n), layer])

    def cand(lit):
        v = int(lit) >> 1
        node = v if v <= n else int(cell_of[v - 1 - n])
        return 2 * node + (int(lit) & 1)

    x = np.full(g.num_vars, g.null, dtype=np.int64)
    for k in range(G):
        a, b = int(gates[k, 0]), int(gates[k, 1])
        l = int(layer[k])
        if mode == SHAPE and prev_rule:
            # slot a must come from the layer directly below
            if var_layer[a >> 1] != l - 1 or (var_layer[b >> 1] == l - 1 and cand(b) < cand(a)):
                a, b = b, a
        elif rng.random() < 0.5:
            a, b = b, a
        v = 2 * (cell_of[k] - 1 - n)
        x[v], x[v + 1] = cand(a), cand(b)
    off = 2 * L * W
    for j, o in enumerate(outs):
        x[off + j] = cand(o)
    return x, cell_on


def fits(layer: np.ndarray, G: int, grid: Grid) -> bool:
    if G == 0:
        return False
    lay = layer[:G]
    return int(lay.max()) <= grid.L and int(np.bincount(lay).max()) <= grid.W
