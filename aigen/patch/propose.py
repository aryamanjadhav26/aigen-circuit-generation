"""Patch proposals on faulty grid states: holes from loop states, the decoder (or the teacher) as a proposer for the
fixing loop, the decode-time rules and the exact completion of E088 (fixing program §5.1 items 7 and 8).

**Holes from a grid state** (``grid_hole``). The live cone of the circuit is an AIG (``debug_loop.live_aig``). A root
cell becomes a one-gate window of that AIG; the output pointer becomes a one-gate window at a buffer gate
``AND(output, TRUE)`` appended to the AIG (its readers: the output only). The requirement is the unified one against
the target (``requirement.aig_requirement``, E071). Levels are the cells' *grid layers*, not the AIG's ASAP levels,
and the depth bound is the root's layer (the output: the last layer), so a patch the bound allows is one the grid can
hold below the root; only signals below the root's layer are available, as for the loop's solver and the teacher.

**Patch to loop edit** (``patch_plan``): new gates become an AND tree with ``("lit", candidate)`` leaves through
``cand_of_var``; the plan has ``exact=False`` so the loop's own verification accepts or reverts it, and
``share=True`` so a gate the patch reuses is placed once.

**Rules** (``RULES``), on truth tables only:
``trivial`` a new gate equal to a constant or to one of its operands (either polarity);
``reapply`` a new gate reading an earlier new gate and one of that gate's own operand signals;
``unused`` new gates the root does not reach are dropped (counted, the proposal is kept);
``dedupe`` one evaluation per root function on the required rows, the fewest gates kept;
``floor`` the least cost any function of the proposal's leaf signals can reach (``requirement.boundary_classes``)
is not below the root's current cost.
**Completion** (``complete``): with S the tables of the proposal's new gates except the last, the pruned signals
(24, ``holes.prune_signals``) and the plain proposal's own last operands, in both polarities, the last gate is
replaced by the depth-legal AND of a pair in S (or its complement) with the least local cost; ties: fewer gates once
unused gates are dropped.
"""
from __future__ import annotations

import dataclasses
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from ..aig import AIG, full_mask
from .holes import MAX_GATES, NEW, Hole, canonical, enumerate_best, local_cost_masks, make_hole, patch_values, \
    prune_signals

RULES = ("trivial", "reapply", "unused", "dedupe", "floor")


# --------------------------------------------------------------------------------------------- holes
def state_view(circ):
    """(aig, cand_of_var, var_of_cell, levels of the AIG's variables as grid layers)."""
    from ..graph.debug_loop import live_aig
    aig, cand, var_of_cell = live_aig(circ)
    lev = [0] * aig.num_vars
    for v in range(aig.n + 1, aig.num_vars):
        lev[v] = int(circ.layer[int(cand[v]) >> 1])
    return aig, cand, var_of_cell, lev


def hole_from_aig(aig: AIG, tt: int, root_var: Optional[int], lev: Sequence[int], bound: int, L: int) -> Hole:
    """A one-gate window of a live-circuit AIG with grid layers ``lev`` as levels: the gate variable ``root_var``
    (bound = its layer; only signals below it are available), or the output pointer when ``root_var`` is None (a buffer
    ``AND(output, TRUE)`` is appended; bound = the last layer ``L``)."""
    if root_var is None:
        a2 = AIG(aig.n, list(aig.gates), list(aig.outputs))
        a2.add_and(aig.outputs[0], 1)                       # buffer: the output's function, read by the output only
        a2.outputs = [2 * (a2.num_vars - 1)]
        h = make_hole(a2, tt, (a2.num_gates - 1,), L)
        levels = list(lev[:aig.num_vars]) + [L + 1]
        return dataclasses.replace(h, levels=levels, bound=int(bound),
                                   avail=[v for v in h.avail if v < a2.num_vars - 1])
    h = make_hole(aig, tt, (root_var - aig.n - 1,), L)
    levels = list(lev[:aig.num_vars])
    return dataclasses.replace(h, levels=levels, bound=int(bound), avail=[u for u in h.avail if levels[u] < bound])


def grid_hole(circ, cell: int, view=None) -> Hole:
    """The hole of root ``cell`` (-1: the output pointer) of a grid state, with grid layers as levels."""
    aig, cand, var_of_cell, lev = view if view is not None else state_view(circ)
    if cell < 0:
        return hole_from_aig(aig, circ.tt, None, lev, circ.L, circ.L)
    return hole_from_aig(aig, circ.tt, var_of_cell[cell], lev, cell // circ.W + 1, circ.L)


def patch_plan(circ, target, patch, cand_of_var):
    """A hole patch (parent-variable operands) as a loop Plan (exact=False, shared subtrees placed once)."""
    from ..graph.debug_loop import Plan
    gates, root = canonical(*patch)

    def conv(o):
        v = o >> 1
        if v >= NEW:
            a, b = gates[v - NEW]
            return ("and", conv(a), conv(b), bool(o & 1))
        return ("lit", int(cand_of_var[v]) ^ (o & 1))

    tree = conv(root)
    ng = len(gates)
    if target.kind == "cell" and tree[0] == "and":
        ng -= 1                                             # the root gate itself is re-wired, not added
    return Plan(target, tree, 0, ng, exact=False, share=True)


# --------------------------------------------------------------------------------------------- checks
def well_formed(h: Hole, patch, vals=None) -> bool:
    """Operands are available signals or earlier new gates, and the root's level is within the bound."""
    avail = set(h.avail) | set(range(1, h.aig.n + 1))
    gates, root = patch
    for i, (a, b) in enumerate(gates):
        for o in (a, b):
            v = o >> 1
            if v >= NEW:
                if v - NEW >= i:
                    return False
            elif v not in avail:
                return False
    v = root >> 1
    if v >= NEW:
        if v - NEW >= len(gates):
            return False
    elif v not in avail:
        return False
    return patch_values(h, patch, vals)[1] <= h.bound


def installed_cost(h: Hole, patch, base_wrong: Optional[int] = None) -> Optional[int]:
    """Local cost after installing the patch in the AIG and simulating it exactly (None if it cannot be installed):
    wrong rows of the installed circuit minus the rows no root function can fix."""
    from .holes import install
    c = install(h, patch)
    if c is None:
        return None
    wrong = (c.simulate()[0] ^ h.tt).bit_count()
    if base_wrong is None:
        base_wrong = (h.aig.simulate()[0] ^ h.tt).bit_count()
    r0, r1 = local_cost_masks(h)
    m = full_mask(h.aig.n)
    f = h.aig.simulate_vars()[h.root_var]
    cur = (f & r0).bit_count() + (~f & m & r1).bit_count()
    return wrong - (base_wrong - cur)


# --------------------------------------------------------------------------------------------- rules
def gate_tables(h: Hole, gates, vals) -> List[int]:
    m = full_mask(h.aig.n)
    out = []
    for a, b in gates:
        def val(o):
            v = o >> 1
            x = out[v - NEW] if v >= NEW else vals[v]
            return x ^ (m if o & 1 else 0)
        out.append(val(a) & val(b))
    return out


def is_trivial(h: Hole, patch, vals) -> bool:
    m = full_mask(h.aig.n)
    gates, _ = patch
    tabs = gate_tables(h, gates, vals)
    for (a, b), t in zip(gates, tabs):
        ops = []
        for o in (a, b):
            v = o >> 1
            ops.append((tabs[v - NEW] if v >= NEW else vals[v]) ^ (m if o & 1 else 0))
        if t == 0 or t == m or any(t == x or t == x ^ m for x in ops):
            return True
    return False


def is_reapplication(patch) -> bool:
    gates, _ = patch
    for a, b in gates:
        for x, y in ((a, b), (b, a)):
            if (x >> 1) >= NEW:
                ka, kb = gates[(x >> 1) - NEW]
                if (y >> 1) in (ka >> 1, kb >> 1):
                    return True
    return False


def leaf_vars(patch) -> List[int]:
    gates, root = patch
    out = {o >> 1 for g in gates for o in g if (o >> 1) < NEW}
    if (root >> 1) < NEW:
        out.add(root >> 1)
    return sorted(out)


def floor_blocks(h: Hole, patch, vals, req, cur_full: int) -> bool:
    """True when no function of the proposal's leaf signals can reach a cost below the root's current one."""
    from ..graph.requirement import boundary_classes
    leaves = leaf_vars(patch)
    least = boundary_classes(req, [vals[v] for v in leaves], h.aig.n)["least_cost"]
    return least >= cur_full


def complete(h: Hole, patch, vals, signals: Sequence[int]):
    """Replace the proposal's last gate by the best depth-legal AND (or NAND) over its earlier new gates, the given
    signals and its own last operands. Returns (patch, predicted local cost)."""
    from ..graph.window_teacher import popcount64
    n = h.aig.n
    m = full_mask(n)
    gates, root = canonical(*patch)
    pre = list(gates[:-1]) if gates else []
    tabs = gate_tables(h, pre, vals)
    gl = []
    for a, b in pre:
        def lv(o):
            v = o >> 1
            return gl[v - NEW] if v >= NEW else h.levels[v]
        gl.append(1 + max(lv(a), lv(b)))
    sig = set(int(v) for v in signals)
    if gates:
        sig |= {o >> 1 for o in gates[-1] if (o >> 1) < NEW}
    elif (root >> 1) < NEW:
        sig.add(root >> 1)
    sig = sorted(sig)
    ops = [2 * v for v in sig] + [2 * (NEW + j) for j in range(len(pre))]
    tv = [vals[v] for v in sig] + tabs
    lev = [h.levels[v] for v in sig] + gl
    uses = [0] * len(sig) + [1 << j for j in range(len(pre))]
    ops = np.array([o + p for o in ops for p in (0, 1)], dtype=np.int64)
    tv = np.array([t ^ (m if p else 0) for t in tv for p in (0, 1)], dtype=np.uint64)
    lev = np.repeat(np.array(lev, dtype=np.int64), 2)
    uses = np.repeat(np.array(uses, dtype=np.int64), 2)
    r0, r1 = (np.uint64(x) for x in local_cost_masks(h))
    mm = np.uint64(m)
    I, J = np.triu_indices(len(ops), 1)
    keep = ((ops[I] >> 1) != (ops[J] >> 1)) & (1 + np.maximum(lev[I], lev[J]) <= h.bound)
    I, J = I[keep], J[keep]
    if not len(I):
        return (gates, root), None
    f = tv[I] & tv[J]
    # ties: fewer gates after dropping unused ones (earlier new gates reached from the pair)
    reach = np.array([_reach_count(b, pre) for b in range(1 << len(pre))], dtype=np.int64)
    needed = reach[uses[I] | uses[J]]
    best = None
    for neg, ff in ((0, f), (1, f ^ mm)):
        c = popcount64(ff & r0) + popcount64(~ff & mm & r1)
        key = c * 16 + needed
        k = int(np.argmin(key))
        if best is None or int(key[k]) < best[0]:
            best = (int(key[k]), int(c[k]), int(I[k]), int(J[k]), neg)
    _, cost, i, j, neg = best
    new = tuple(pre) + ((int(ops[i]), int(ops[j])),)
    out = canonical(new, 2 * (NEW + len(pre)) + neg)
    return out, cost


def _reach_count(bits: int, pre) -> int:
    """New gates reached from the earlier gates in ``bits`` (a gate reaches the gates it reads)."""
    seen = set()
    stack = [j for j in range(len(pre)) if bits >> j & 1]
    while stack:
        j = stack.pop()
        if j in seen:
            continue
        seen.add(j)
        for o in pre[j]:
            if (o >> 1) >= NEW:
                stack.append((o >> 1) - NEW)
    return len(seen)


def apply_rules(h: Hole, patches: List, option: str, vals=None, req=None, prune: int = 24,
                counters: Optional[Dict[str, int]] = None) -> List[Tuple[tuple, Optional[int]]]:
    """Apply an inference option (``plain``, ``rules``, ``complete``) to decoded patches (None = malformed). Returns
    [(patch, predicted local cost or None)] in decode order; ``counters`` receives what each rule removed."""
    from ..graph.requirement import aig_requirement
    cnt = counters if counters is not None else {}

    def bump(k, v=1):
        cnt[k] = cnt.get(k, 0) + v

    vals = vals if vals is not None else h.aig.simulate_vars()
    out = []
    bump("decoded", len(patches))
    ok = []
    for p in patches:
        if p is None or not well_formed(h, p, vals):
            bump("malformed")
            continue
        ok.append(p)
    if option == "plain":
        return [(p, None) for p in ok]
    if option not in ("rules", "complete"):
        raise ValueError(f"unknown inference option {option}")
    req = req if req is not None else aig_requirement(h.aig, h.tt, h.root_var)
    m = full_mask(h.aig.n)
    cur = vals[h.root_var]
    cur_full = req.cost(cur)
    care = req.req0 | req.req1
    seen: Dict[int, int] = {}
    for p in ok:
        if is_trivial(h, p, vals):
            bump("trivial")
            continue
        if is_reapplication(p):
            bump("reapply")
            continue
        c = canonical(*p)
        if len(c[0]) < len(p[0]):
            bump("unused", len(p[0]) - len(c[0]))
        p = c
        if floor_blocks(h, p, vals, req, cur_full):
            bump("floor")
            continue
        if option == "complete":
            p2, cost = complete(h, p, vals, prune_signals(h, prune, vals))
            if p2 is not None and well_formed(h, p2, vals):
                p = p2
        f, _ = patch_values(h, p, vals)
        key = f & care
        if key in seen:
            j = seen[key]
            if len(p[0]) < len(out[j][0][0]):
                out[j] = (p, None)
            bump("dedupe")
            continue
        seen[key] = len(out)
        out.append((p, None))
    bump("evaluated", len(out))
    r0, r1 = local_cost_masks(h)
    res = []
    for p, _ in out:
        f, _ = patch_values(h, p, vals)
        res.append((p, (f & r0).bit_count() + (~f & m & r1).bit_count()))
    return res


# --------------------------------------------------------------------------------------------- proposers
_NETS: Dict[tuple, object] = {}


def load_patch_net(path: str, device="cpu"):
    """A patch network, cached per process (forked loop workers load it once)."""
    key = (path, str(device))
    if key not in _NETS:
        from .train import load_net
        _NETS[key] = load_net(path, torch.device(device))
    return _NETS[key]


class NetProposer:
    """``proposer(circ, roots, K) -> [[Plan, ...] per root]`` from the patch decoder: the greedy patch and K - 1
    samples per root, gate budget ``budget``, under an inference option. Counters in ``self.counts``."""

    def __init__(self, ckpt: str, budget: int = 3, option: str = "plain", device="cpu", seed: int = 0,
                 prune: int = 24, temperature: float = 1.0):
        self.ckpt, self.budget, self.option, self.device = ckpt, int(budget), option, device
        self.net = load_patch_net(ckpt, device)
        self.gen = torch.Generator(device=device).manual_seed(int(seed))
        self.prune, self.temperature = prune, temperature
        self.counts: Dict[str, float] = {}

    def holes(self, circ, roots, view):
        return [grid_hole(circ, t.cell if t.kind == "cell" else -1, view) for t in roots]

    def decode(self, holes: List[Hole], K: int):
        from .model import actions_to_patch, collate, featurize
        net = self.net
        need = max(1 + h.aig.n + h.aig.num_gates for h in holes)
        if need > net.T:
            net.set_tokens(need)
        T = net.T
        exs = [featurize(h, T, kmax=self.budget, slots=net.S) for h in holes]
        b = {k: v.to(self.device) for k, v in collate(exs, None, T, net.S).items()}
        g = net.decode(b, 0)
        smp = net.decode(b, K - 1, temperature=self.temperature, generator=self.gen) if K > 1 else None
        out = []
        for i, e in enumerate(exs):
            ps = [actions_to_patch(g[i, 0].tolist(), e, T, net.S)]
            if smp is not None:
                ps += [actions_to_patch(smp[i, q].tolist(), e, T, net.S) for q in range(K - 1)]
            out.append(ps)
        return out

    def __call__(self, circ, roots, K: int):
        t0 = time.perf_counter()
        view = state_view(circ)
        holes = self.holes(circ, roots, view)
        decoded = self.decode(holes, K)
        plans = []
        for t, h, ps in zip(roots, holes, decoded):
            kept = apply_rules(h, ps, self.option, prune=self.prune, counters=self.counts)
            plans.append([patch_plan(circ, t, p, view[1]) for p, _ in kept])
        self.counts["seconds"] = self.counts.get("seconds", 0.0) + time.perf_counter() - t0
        return plans


class TeacherProposer:
    """The enumerating teacher as the loop's patch (E075 ``lt``): per root, the fewest-gate patch at the least cost
    for each budget 1..max_gates, then further least-cost patches of the largest budget, up to K."""

    def __init__(self, max_gates: int = 3, signals: Optional[int] = 24, keep: int = 64, seed: int = 0):
        self.max_gates, self.signals, self.keep = int(max_gates), signals, int(keep)
        self.rng = np.random.default_rng(seed)
        self.counts: Dict[str, float] = {}

    def __call__(self, circ, roots, K: int):
        t0 = time.perf_counter()
        view = state_view(circ)
        plans = []
        for t in roots:
            h = grid_hole(circ, t.cell if t.kind == "cell" else -1, view)
            bs = enumerate_best(h, self.max_gates, keep=self.keep, signals=self.signals, rng=self.rng)
            chosen, seen = [], set()
            for k in range(1, self.max_gates + 1):
                if bs.min_cost[k] >= bs.cur_cost or not bs.sets[k]:
                    continue
                p = min(bs.sets[k], key=lambda q: len(q[0]))
                if p not in seen:
                    seen.add(p)
                    chosen.append(p)
            for p in bs.sets.get(self.max_gates, []):
                if len(chosen) >= K:
                    break
                if p not in seen and bs.min_cost[self.max_gates] < bs.cur_cost:
                    seen.add(p)
                    chosen.append(p)
            plans.append([patch_plan(circ, t, p, view[1]) for p in chosen[:K]])
        self.counts["seconds"] = self.counts.get("seconds", 0.0) + time.perf_counter() - t0
        return plans
