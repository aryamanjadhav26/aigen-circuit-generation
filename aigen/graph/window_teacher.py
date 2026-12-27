"""Window teacher on grid states (E071, E072): every 0-3-gate patch at a root, scored by the unified requirement.

``enumerate_costs`` generalizes ``patch.holes.enumerate_patches`` from correct parents to any state: instead of
"meets the requirement on every care row" it scores every candidate root function f by its local cost
``|f & req0| + |~f & req1|`` (``requirement.Requirement``; neither rows cost the same for every f and are left
out), so a window is

* **exact**        some patch reaches cost 0 (every required row right),
* **approximate**  some patch lowers the cost, none reaches 0,
* **infeasible**   no patch within the cap lowers the cost,
* **clean**        the root's required rows are already right (nothing to gain here).

Shapes are those of the patch bank: a literal (0 gates), one gate, a 2-gate chain, and at 3 gates the chain, the
balanced tree and the shared shape; every gate non-degenerate; both root polarities (a complemented root is a
gate whose readers invert). Signals are the inputs and the *live* cells in layers below the root (the output may
also take a constant); a gate's level is one more than its deeper input, and the root gate must sit at or below
the root's layer (the output: the grid's last layer). Free-cell room is not checked here; ``root_labels`` installs
the solver's patch, which does check it.

``least_cost_trees`` / ``least_cost_plans`` (2026-11-19) run the same enumeration but return the cheapest patch of
each size as a loop ``Plan``: the least-cost patch builder behind ``Solver(builder="enumerate")``.

``prune`` keeps the M signals that best separate rows needing 0 from rows needing 1 (distinguishing power
``|req1 & s| * |req0 & ~s| + |req1 & ~s| * |req0 & s|``), the cheap teacher whose recall E071 measures.
Tables are one uint64 word (at most 6 inputs).
"""
from __future__ import annotations

import time
from typing import Dict, Optional

import numpy as np

from .debug_loop import Circuit, Solver, apply_plan, int_of, tree_cost

U = np.uint64
M1, M2, M4 = U(0x5555555555555555), U(0x3333333333333333), U(0x0F0F0F0F0F0F0F0F)
H01 = U(0x0101010101010101)
CLASSES = ("clean", "exact", "approximate", "infeasible")


def popcount64(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=U)
    with np.errstate(over="ignore"):
        x = x - ((x >> U(1)) & M1)
        x = (x & M2) + ((x >> U(2)) & M2)
        x = (x + (x >> U(4))) & M4
        return ((x * H01) >> U(56)).astype(np.int64)


def literals_for(circ: Circuit, cell: int):
    """(vals (N,) uint64, levels (N,), var ids (N,)) of the signals a window at ``cell`` (-1: the output) may
    read: inputs and live cells below it, both polarities; constants only for the output."""
    if circ.K != 1:
        raise ValueError("the window teacher handles at most 6 inputs")
    n, W = circ.n, circ.W
    lim = circ.L + 1 if cell < 0 else cell // W + 1
    nodes = list(range(1, 1 + n)) + [1 + n + c for c in np.flatnonzero(circ.live) if c // W + 1 < lim]
    mask = U(circ.imask)
    v = np.array([circ.wcols[nd, 0] for nd in nodes], dtype=U)
    lev = np.array([0 if nd <= n else (nd - 1 - n) // W + 1 for nd in nodes], dtype=np.int64)
    vals = np.stack([v, v ^ mask], 1).reshape(-1)
    levs = np.repeat(lev, 2)
    vids = np.repeat(np.array(nodes, dtype=np.int64), 2)
    if cell < 0:
        vals = np.concatenate([[U(0), mask], vals])
        levs = np.concatenate([[0, 0], levs])
        vids = np.concatenate([[-1, -2], vids])
    return vals, levs, vids


def prune(vals, levs, vids, req0: int, req1: int, M: Optional[int]):
    """Keep the M variables (both polarities) that best separate required-0 from required-1 rows."""
    if M is None:
        return vals, levs, vids
    uniq = np.unique(vids)
    if len(uniq) <= M:
        return vals, levs, vids
    r0, r1 = U(req0), U(req1)
    score = {}
    for v in uniq:
        s = vals[np.flatnonzero(vids == v)[0]]
        a1, a0 = popcount64(r1 & s), popcount64(r0 & ~s)
        b1, b0 = popcount64(r1 & ~s), popcount64(r0 & s)
        score[int(v)] = int(a1 * a0 + b1 * b0)
    keep = set(sorted(score, key=lambda v: (-score[v], v))[:M])
    sel = np.array([int(v) in keep for v in vids])
    return vals[sel], levs[sel], vids[sel]


def enumerate_costs(vals, levs, vids, req0: int, req1: int, bound: int, max_gates: int, mask: int,
                    cur_cost: int, chunk: int = 32, allow_lit: bool = True) -> Dict[str, object]:
    """Score every patch of up to ``max_gates`` gates. Returns per gate count the number of exact and
    improving candidates and the best cost, the distinct exact / improving root functions over all sizes, the
    fewest gates of an exact and of an improving patch (-1: none), and the best cost reached."""
    mask = U(mask)
    r0, r1 = U(req0), U(req1)
    nl = len(vals)
    by = {g: {"exact": 0, "improving": 0, "best": 1 << 30} for g in range(max_gates + 1)}
    ex_f, im_f = [], []

    def score(f, ok, g):
        """f: array of root functions (positive polarity); ok: legal & non-degenerate mask (same shape)."""
        if not ok.any():
            return
        for ff in (f, f ^ mask):
            sel = ff[ok]
            cost = popcount64(sel & r0) + popcount64(~sel & r1)
            ex = cost == 0
            im = cost < cur_cost
            d = by[g]
            d["exact"] += int(ex.sum())
            d["improving"] += int(im.sum())
            d["best"] = min(d["best"], int(cost.min()))
            if ex.any():
                ex_f.append(np.unique(sel[ex]))
            if im.any():
                im_f.append(np.unique(sel[im]))

    # 0 gates: an existing signal (one polarity each; both are in the list)
    if allow_lit and nl:
        cost = popcount64(vals & r0) + popcount64(~vals & r1)
        ok = levs <= bound
        if ok.any():
            c = cost[ok]
            by[0].update(exact=int((c == 0).sum()), improving=int((c < cur_cost).sum()), best=int(c.min()))
            if (c == 0).any():
                ex_f.append(np.unique(vals[ok][c == 0]))
            if (c < cur_cost).any():
                im_f.append(np.unique(vals[ok][c < cur_cost]))
    if max_gates >= 1 and nl >= 2:
        I, J = np.triu_indices(nl, 1)
        keep = vids[I] != vids[J]
        I, J = I[keep], J[keep]
        f1 = vals[I] & vals[J]
        nd = (f1 != 0) & (f1 != vals[I]) & (f1 != vals[J])
        I, J, f1 = I[nd], J[nd], f1[nd]
        l1 = 1 + np.maximum(levs[I], levs[J])
        score(f1, l1 <= bound, 1)
        n1 = len(f1)
        v1 = np.stack([f1, f1 ^ mask], 1)                                  # (n1, 2)
        if max_gates >= 2 and n1:
            for s in range(0, n1, chunk):
                a = v1[s:s + chunk]                                         # (c, 2)
                la = l1[s:s + chunk]
                f2 = a[:, :, None] & vals[None, None, :]                    # (c, 2, nl)
                nd2 = (f2 != 0) & (f2 != a[:, :, None]) & (f2 != vals[None, None, :])
                l2 = np.broadcast_to(1 + np.maximum(la[:, None, None], levs[None, None, :]), f2.shape)
                score(f2, nd2 & (l2 <= bound), 2)
                if max_gates >= 3:
                    v2 = np.stack([f2, f2 ^ mask], -1)                      # (c, 2, nl, 2)
                    f3 = v2[..., None] & vals                               # chain (c, 2, nl, 2, nl)
                    nd3 = nd2[..., None, None] & (f3 != 0) & (f3 != v2[..., None]) & (f3 != vals)
                    l3 = 1 + np.maximum(l2[..., None, None], levs)
                    score(f3, nd3 & (l3 <= bound), 3)
                    ac = np.arange(s, s + len(a))                           # shared: AND(±g2, ±g1)
                    fs = v2[..., None] & v1[ac][:, None, None, None, :]
                    nds = nd2[..., None, None] & (fs != 0) & (fs != v2[..., None]) & \
                        (fs != v1[ac][:, None, None, None, :])
                    ls = np.broadcast_to(l2[..., None, None] + 1, fs.shape)
                    score(fs, nds & (ls <= bound), 3)
            if max_gates >= 3:                                              # tree: AND(±g1a, ±g1b), a < b
                for s in range(0, n1, chunk):
                    A = np.arange(s, min(n1, s + chunk))
                    B = np.arange(n1)
                    ft = v1[A][:, None, :, None] & v1[B][None, :, None, :]  # (c, n1, 2, 2)
                    nd = (ft != 0) & (ft != v1[A][:, None, :, None]) & (ft != v1[B][None, :, None, :])
                    lt = np.broadcast_to((1 + np.maximum(l1[A][:, None], l1[B][None, :]))[:, :, None, None], ft.shape)
                    upper = np.broadcast_to((A[:, None] < B[None, :])[:, :, None, None], ft.shape)
                    score(ft, nd & (lt <= bound) & upper, 3)
    exact = np.unique(np.concatenate(ex_f)) if ex_f else np.zeros(0, U)
    impr = np.unique(np.concatenate(im_f)) if im_f else np.zeros(0, U)
    min_ex = next((g for g in range(max_gates + 1) if by[g]["exact"]), -1)
    min_im = next((g for g in range(max_gates + 1) if by[g]["improving"]), -1)
    best = min(d["best"] for d in by.values())
    return {"by_gates": by, "exact_funcs": exact, "improving_funcs": impr, "min_exact_gates": min_ex,
            "min_improving_gates": min_im, "best_cost": best if best < (1 << 30) else cur_cost}


def least_cost_trees(vals, levs, cands, req0: int, req1: int, bound: int, max_gates: int, mask: int,
                     chunk: int = 32) -> Dict[int, tuple]:
    """For every gate count g = 0..max_gates, the least local cost ``|f & req0| + |~f & req1|`` of a patch of g gates
    over the given literals and one patch reaching it (2026-11-19, the least-cost patch builder). Shapes, degeneracy
    and depth rules are ``enumerate_costs``'; ``cands`` are the literals' grid candidates, so the patch comes out in the
    loop's tree form (``("lit", cand)``, ``("and", left, right, neg)``). The shared shape repeats its first gate in the
    tree: install it with ``Plan.share``. Returns {g: (cost, tree)}, ``(1 << 30, None)`` when no legal patch has g
    gates. Unlike ``Solver.best_plan`` the patch may leave some required rows wrong (or break a right one) whenever
    that lowers the cost: it is the cheapest patch within the size, not the exact target or one half of it."""
    mask, r0, r1 = U(mask), U(req0), U(req1)
    vals, levs, cands = np.asarray(vals, U), np.asarray(levs, np.int64), np.asarray(cands, np.int64)
    BIG = 1 << 30
    best = {g: (BIG, None) for g in range(max_gates + 1)}

    def cost(f):
        return popcount64(f & r0) + popcount64(~f & mask & r1)

    def offer(g, f, ok, tree_at, both=True):
        """Score the legal candidates ``f[ok]`` (with the top gate complemented too when ``both``); keep the best."""
        idx = np.flatnonzero(np.broadcast_to(ok, f.shape))
        if not len(idx):
            return
        sel = f.reshape(-1)[idx]
        for neg in ((0, 1) if both else (0,)):
            c = cost(sel ^ mask if neg else sel)
            k = int(np.argmin(c))
            if int(c[k]) < best[g][0]:
                ix = (int(i) for i in np.unravel_index(int(idx[k]), f.shape))
                best[g] = (int(c[k]), tree_at(*ix, neg) if both else tree_at(*ix))

    def lit(i):
        return ("lit", int(cands[i]))

    nl = len(vals)
    if nl:
        offer(0, vals, levs <= bound, lit, both=False)
    if max_gates < 1 or nl < 2:
        return best
    I, J = np.triu_indices(nl, 1)
    k = (cands[I] >> 1) != (cands[J] >> 1)
    I, J = I[k], J[k]
    f1 = vals[I] & vals[J]
    nd = (f1 != 0) & (f1 != vals[I]) & (f1 != vals[J])
    I, J, f1 = I[nd], J[nd], f1[nd]
    l1 = 1 + np.maximum(levs[I], levs[J])
    n1 = len(f1)
    if not n1:
        return best

    def g1(a, neg):
        return ("and", lit(I[a]), lit(J[a]), bool(neg))

    offer(1, f1, l1 <= bound, g1)
    v1 = np.stack([f1, f1 ^ mask], 1)                                       # (n1, 2)
    if max_gates >= 2:
        for s in range(0, n1, chunk):
            a = v1[s:s + chunk]
            la = l1[s:s + chunk]
            f2 = a[:, :, None] & vals[None, None, :]                        # (c, 2, nl)
            nd2 = (f2 != 0) & (f2 != a[:, :, None]) & (f2 != vals[None, None, :])
            l2 = np.broadcast_to(1 + np.maximum(la[:, None, None], levs[None, None, :]), f2.shape)

            def t2(i, p1, m, neg, s=s):
                return ("and", g1(s + i, p1), lit(m), bool(neg))
            offer(2, f2, nd2 & (l2 <= bound), t2)
            if max_gates >= 3:
                v2 = np.stack([f2, f2 ^ mask], -1)                          # (c, 2, nl, 2)
                f3 = v2[..., None] & vals                                   # chain (c, 2, nl, 2, nl)
                nd3 = nd2[..., None, None] & (f3 != 0) & (f3 != v2[..., None]) & (f3 != vals)
                l3 = 1 + np.maximum(l2[..., None, None], levs)
                offer(3, f3, nd3 & (l3 <= bound),
                      lambda i, p1, m, p2, m2, neg, t2=t2: ("and", t2(i, p1, m, p2), lit(m2), bool(neg)))
                gb = v1[s:s + len(a)][:, None, None, None, :]               # shared: AND(±g2, ±g1), the same g1
                fs = v2[..., None] & gb                                     # (c, 2, nl, 2, 2)
                nds = nd2[..., None, None] & (fs != 0) & (fs != v2[..., None]) & (fs != gb)
                ls = np.broadcast_to(l2[..., None, None] + 1, fs.shape)
                offer(3, fs, nds & (ls <= bound),
                      lambda i, p1, m, p2, pb, neg, t2=t2, s=s: ("and", t2(i, p1, m, p2), g1(s + i, pb), bool(neg)))
        if max_gates >= 3:                                                  # tree: AND(±g1a, ±g1b), a < b
            for s in range(0, n1, chunk):
                A = np.arange(s, min(n1, s + chunk))
                B = np.arange(n1)
                ft = v1[A][:, None, :, None] & v1[B][None, :, None, :]      # (c, n1, 2, 2)
                ndt = (ft != 0) & (ft != v1[A][:, None, :, None]) & (ft != v1[B][None, :, None, :])
                lt = np.broadcast_to((1 + np.maximum(l1[A][:, None], l1[B][None, :]))[:, :, None, None], ft.shape)
                up = np.broadcast_to((A[:, None] < B[None, :])[:, :, None, None], ft.shape)
                offer(3, ft, ndt & (lt <= bound) & up,
                      lambda i, b, pa, pb, neg, s=s: ("and", g1(s + i, pa), g1(b, pb), bool(neg)))
    return best


def least_cost_plans(circ: Circuit, t, cap: Optional[int] = None, signals: Optional[int] = 24, budget: int = 80):
    """The least-cost patch builder at one root (a ``debug_loop.Target``): for each window size up to
    ``min(cap, 3)`` (the root gate counts when the root is a cell, as in ``Solver``), the cheapest patch over the
    ``signals`` best-separating literals (``prune``), as an unverified ``Plan`` whose ``gain`` is the predicted drop in
    wrong rows (exact for an installable patch: simulation is row-wise). Only patches that lower the cost are
    returned. Free-cell room is not checked (``apply_plan`` does)."""
    from .debug_loop import Plan
    cell = t.cell if t.kind == "cell" else -1
    req1 = t.req & t.care
    req0 = t.care & ~t.req & circ.imask
    vals, levs, vids = literals_for(circ, cell)
    cands = np.where(vids >= 0, 2 * vids + (np.arange(len(vids)) % 2), (vids == -2).astype(np.int64))
    if signals is not None:
        sel = prune(vals, np.arange(len(vids)), vids, req0, req1, int(signals))[1]     # indices of the kept literals
        vals, levs, cands = vals[sel], levs[sel], cands[sel]
    bound = circ.L if cell < 0 else cell // circ.W + 1
    top = 3 if cap is None else min(3, int(cap))
    out = []
    for g, (c, tree) in least_cost_trees(vals, levs, cands, req0, req1, bound, top, circ.imask).items():
        new = g if cell < 0 else max(g - 1, 0)
        if tree is None or c >= t.gain or new > budget:
            continue
        out.append(Plan(t, tree, int(t.gain - c), new, exact=False, share=True))
    return out


def window_class(cur_cost: int, res: dict) -> str:
    if cur_cost == 0:
        return "clean"
    if len(res["exact_funcs"]):
        return "exact"
    if len(res["improving_funcs"]):
        return "approximate"
    return "infeasible"


def teach_root(circ: Circuit, cell: int, req, max_gates: int = 3, M: Optional[int] = None) -> dict:
    """Enumerate one root (``cell``; -1 the output) with ``req`` its Requirement. Returns the enumeration plus
    class, current cost, wall time and the number of signals used."""
    t0 = time.perf_counter()
    vals, levs, vids = literals_for(circ, cell)
    vals, levs, vids = prune(vals, levs, vids, req.req0, req.req1, M)
    if cell < 0:
        bound, cur = circ.L, (circ.wrong - req.best_cost())
    else:
        bound = cell // circ.W + 1
        cur_f = int_of(circ.wcols[1 + circ.n + cell])
        cur = req.cost(cur_f) - req.best_cost()
    res = enumerate_costs(vals, levs, vids, req.req0, req.req1, bound, max_gates, circ.imask, cur,
                          allow_lit=True)
    res.update(cls=window_class(cur, res), cur_cost=int(cur), wall_s=time.perf_counter() - t0,
               signals=int(len(np.unique(vids))))
    return res


def root_labels(circ: Circuit, cap: int = 3, budget: int = 80) -> Dict[int, dict]:
    """Per live root (cell index; -1 the output): the gain in wrong rows the oracle solver's best patch of at
    most ``cap`` gates actually achieves once installed (0 if none, or if it finds no room), its window size,
    and the solver's class (exact: a cap-sized exact patch exists; approximate: only a partial one; infeasible;
    clean: no wrong row reaches the root)."""
    s = Solver(circ, budget, cap=cap)
    out = {}
    for t in circ.targets():
        key = t.cell if t.kind == "cell" else -1
        if t.gain == 0:
            out[key] = {"gain": 0, "size": -1, "cls": "clean", "reach": 0, "layer": t.layer}
            continue
        p = s.best_plan(t)
        if p is None:
            out[key] = {"gain": 0, "size": -1, "cls": "infeasible", "reach": t.gain, "layer": t.layer}
            continue
        exact = s.exact_plan(t) is not None
        c = Circuit(circ.g, circ.x, circ.tt)
        ok = apply_plan(c, p)
        out[key] = {"gain": (circ.wrong - c.wrong) if ok else 0, "size": tree_cost(p.tree), "reach": t.gain,
                    "cls": "exact" if exact else "approximate", "placed": bool(ok), "layer": t.layer}
    return out
