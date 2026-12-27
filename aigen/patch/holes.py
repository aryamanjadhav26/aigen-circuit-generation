"""Holes in correct AIGs, their per-row requirement, every valid complete patch, and installation.

Terminology (docs/patch_construction/README.md §2):

* A **window** is a single-output group of 1-3 AND gates of a correct circuit: a root gate plus gates of its
  fan-in cone whose every reader is inside the window (so only the root is read from outside).
* The **hole** is the circuit with the window erased and everything else frozen.
* The **requirement** on each truth-table row: if flipping the root flips the output there (care row), the
  root must take its original value; otherwise don't-care. The original circuit is correct, so the erased
  gates (the *reference patch*) always satisfy it.
* **Available signals**: primary inputs and gates outside the window and outside the root's transitive
  fan-out (using a fan-out gate would make a cycle). The constant is not a signal.
* The **depth bound** of the hole: the largest level the patch root may have so the circuit depth stays
  within ``D`` (the 6-layer grid of E015).

A **patch** is ``(gates, root)``. Operands are ``2*v + pol`` where ``v`` is a variable of the parent AIG for
an existing signal, or ``NEW + j`` for the j-th new gate of the patch. ``gates`` is a tuple of operand pairs;
``root`` is the operand that replaces the root (a new gate, or an existing signal for a 0-gate patch).
``canonical`` gives every structurally identical patch the same form (AND inputs sorted, gates in a fixed
post-order), so structurally distinct patches can be counted and deduplicated.

Tables are Python ints (row r = bit r) for scalars and uint64 numpy arrays for vectorised enumeration, so
everything here works up to 6 inputs.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..aig import AIG, full_mask

NEW = 1 << 12                    # variable ids >= NEW are new patch gates (NEW + j)
MAX_GATES = 3

Patch = Tuple[Tuple[Tuple[int, int], ...], int]


# --------------------------------------------------------------------------------------- structure
def readers_of(aig: AIG) -> List[List[int]]:
    """For every variable, the gate indices that read it."""
    rd: List[List[int]] = [[] for _ in range(aig.num_vars)]
    for k, (a, b) in enumerate(aig.gates):
        rd[a >> 1].append(k)
        if (b >> 1) != (a >> 1):
            rd[b >> 1].append(k)
    return rd


def output_vars(aig: AIG) -> set:
    return {o >> 1 for o in aig.outputs}


def windows(aig: AIG, max_size: int = MAX_GATES) -> List[Tuple[int, ...]]:
    """Every single-output window of 1..max_size gates, as sorted gate-index tuples with the root last
    (the root is the window gate with the highest index; it is the only one read from outside)."""
    rd = readers_of(aig)
    outs = output_vars(aig)
    base = aig.n + 1
    found = set()
    for r in range(aig.num_gates):
        frontier = [frozenset([r])]
        seen = {frozenset([r])}
        while frontier:
            nxt = []
            for w in frontier:
                found.add(w)
                if len(w) >= max_size:
                    continue
                for g in w:
                    for lit in aig.gates[g]:
                        v = lit >> 1
                        if v < base:
                            continue
                        c = v - base
                        if c in w or v in outs:
                            continue
                        if all(x in w for x in rd[v]):
                            w2 = w | {c}
                            if w2 not in seen:
                                seen.add(w2)
                                nxt.append(w2)
            frontier = nxt
    res = []
    for w in found:
        root = max(w)
        res.append(tuple(sorted(w - {root})) + (root,))
    return sorted(res, key=lambda t: (len(t), t))


def transitive_fanout(aig: AIG, var: int) -> set:
    """Gate variables that (transitively) read ``var``."""
    rd = readers_of(aig)
    base = aig.n + 1
    out, stack = set(), [var]
    while stack:
        v = stack.pop()
        for k in rd[v]:
            u = base + k
            if u not in out:
                out.add(u)
                stack.append(u)
    return out


def dist_to_output(aig: AIG, stop: Optional[set] = None) -> List[int]:
    """Number of AND gates strictly after each variable on its longest path to an output (-1: no path).
    Gate variables in ``stop`` (an erased window) keep their own distance but pass none to their fan-ins."""
    d = [-1] * aig.num_vars
    for o in aig.outputs:
        d[o >> 1] = max(d[o >> 1], 0)
    base = aig.n + 1
    for k in reversed(range(aig.num_gates)):
        v = base + k
        if d[v] < 0 or (stop and v in stop):
            continue
        for lit in aig.gates[k]:
            u = lit >> 1
            d[u] = max(d[u], d[v] + 1)
    return d


# --------------------------------------------------------------------------------------------- holes
@dataclass
class Hole:
    aig: AIG                 # the parent (correct) circuit
    tt: int                  # its target table (single output)
    window: Tuple[int, ...]  # gate indices, root last
    care: int                # rows where the root is observable at the output
    req: int                 # required root value on care rows (0 elsewhere)
    avail: List[int]         # available signal variables (no constant)
    levels: List[int]        # level of every parent variable
    bound: int               # max level of the patch root
    depth_limit: int

    @property
    def root_var(self) -> int:
        return self.aig.n + 1 + self.window[-1]

    @property
    def size(self) -> int:
        return len(self.window)

    def reference(self) -> Patch:
        """The erased gates as a patch (canonical)."""
        base = self.aig.n + 1
        idx = {base + g: j for j, g in enumerate(self.window)}

        def op(lit):
            v = lit >> 1
            return 2 * (NEW + idx[v]) + (lit & 1) if v in idx else lit

        gates = tuple((op(a), op(b)) for a, b in (self.aig.gates[g] for g in self.window))
        return canonical(gates, 2 * (NEW + len(self.window) - 1))


def make_hole(aig: AIG, tt: int, window: Sequence[int], depth_limit: int) -> Hole:
    if aig.m != 1:
        raise ValueError("single-output circuits only")
    from ..graph.requirement import aig_requirement
    base = aig.n + 1
    root = base + window[-1]
    # the unified requirement against the target (E071): on a correct parent it is the observability rows
    # with the root's own value; on a faulty one it asks for whatever makes the target right
    r = aig_requirement(aig, tt, root)
    care, req = r.care, r.req
    wv = {base + g for g in window}
    tfo = transitive_fanout(aig, root)
    avail = [v for v in range(1, aig.num_vars) if v not in wv and v not in tfo]
    lev = aig.levels()
    dist = dist_to_output(aig)
    bound = depth_limit - max(dist[root], 0)
    return Hole(aig, int(tt), tuple(window), care, req, avail, lev, bound, depth_limit)


# ------------------------------------------------------------------------------------------ patches
def canonical(gates: Sequence[Tuple[int, int]], root: int) -> Patch:
    """Structural canonical form: drop unused gates, sort AND inputs by a structural key, order gates by
    post-order from the root (children in key order), renumber."""
    gates = list(gates)
    memo: Dict[int, tuple] = {}

    def vkey(v):
        if v < NEW:
            return (0, v)
        j = v - NEW
        if j not in memo:
            a, b = gates[j]
            ka, kb = okey(a), okey(b)
            memo[j] = (1,) + tuple(sorted([ka, kb]))
        return memo[j]

    def okey(o):
        return (vkey(o >> 1), o & 1)

    order: List[int] = []
    seen = set()

    def visit(o):
        v = o >> 1
        if v < NEW:
            return
        j = v - NEW
        if j in seen:
            return
        seen.add(j)
        a, b = gates[j]
        for c in sorted([a, b], key=okey):
            visit(c)
        order.append(j)

    visit(root)
    ren = {j: i for i, j in enumerate(order)}

    def rop(o):
        v = o >> 1
        return o if v < NEW else 2 * (NEW + ren[v - NEW]) + (o & 1)

    out = []
    for j in order:
        a, b = gates[j]
        a, b = sorted([a, b], key=okey)
        out.append((rop(a), rop(b)))
    return tuple(out), rop(root)


def topo_orders(patch: Patch) -> List[Patch]:
    """Every gate order of the patch that respects its dependencies (renumbered), root = last gate."""
    gates, root = patch
    G = len(gates)
    res = []
    for perm in permutations(range(G)):           # perm[i] = old index of the gate placed at i
        pos = {old: i for i, old in enumerate(perm)}
        ok = True
        for i, old in enumerate(perm):
            for o in gates[old]:
                if (o >> 1) >= NEW and pos[(o >> 1) - NEW] >= i:
                    ok = False
        if not ok:
            continue

        def rop(o):
            return o if (o >> 1) < NEW else 2 * (NEW + pos[(o >> 1) - NEW]) + (o & 1)

        res.append((tuple((rop(gates[old][0]), rop(gates[old][1])) for old in perm), rop(root)))
    return res


def patch_values(h: Hole, patch: Patch, vals: Optional[List[int]] = None) -> Tuple[int, int]:
    """(table of the patch root operand, level of the patch root)."""
    mask = full_mask(h.aig.n)
    vals = vals if vals is not None else h.aig.simulate_vars()
    gates, root = patch
    gv, gl = [], []

    def val(o):
        v = o >> 1
        if v >= NEW:
            x, l = gv[v - NEW], gl[v - NEW]
        else:
            x, l = vals[v], h.levels[v]
        return (x ^ (mask if o & 1 else 0)), l

    for a, b in gates:
        (va, la), (vb, lb) = val(a), val(b)
        gv.append(va & vb)
        gl.append(1 + max(la, lb))
    return val(root)


def satisfies(h: Hole, patch: Patch, vals: Optional[List[int]] = None) -> bool:
    """Patch meets the requirement on every care row and the depth bound (no installation needed)."""
    f, lev = patch_values(h, patch, vals)
    return ((f ^ h.req) & h.care) == 0 and lev <= h.bound


def install(h: Hole, patch: Patch) -> Optional[AIG]:
    """The circuit with the window replaced by the patch (pruned), or None if the patch is malformed
    (points at an unavailable signal or an undefined gate)."""
    aig = h.aig
    base = aig.n + 1
    avail = set(h.avail) | set(range(1, base))
    gates, root = patch
    for a, b in gates:
        for o in (a, b):
            v = o >> 1
            if v < NEW and v not in avail:
                return None
    for i, (a, b) in enumerate(gates):
        for o in (a, b):
            if (o >> 1) >= NEW and (o >> 1) - NEW >= i:
                return None
    if (root >> 1) < NEW and (root >> 1) not in avail:
        return None
    if (root >> 1) >= NEW and (root >> 1) - NEW >= len(gates):
        return None
    out = AIG(aig.n)
    memo: Dict[int, int] = {0: 0}
    for i in range(1, base):
        memo[i] = 2 * i
    rootv = h.root_var
    pmemo: Dict[int, int] = {}

    def build_op(o):                                  # operand of the patch -> literal in out
        v = o >> 1
        if v >= NEW:
            j = v - NEW
            if j not in pmemo:
                a, b = gates[j]
                pmemo[j] = out.add_and(build_op(a), build_op(b))
            return pmemo[j] ^ (o & 1)
        return build_var(v) ^ (o & 1)

    def build_var(v):                                 # parent variable -> positive literal in out
        if v in memo:
            return memo[v]
        if v == rootv:
            lit = build_op(root)
        else:
            a, b = aig.gates[v - base]
            la = build_var(a >> 1) ^ (a & 1)
            lb = build_var(b >> 1) ^ (b & 1)
            lit = out.add_and(la, lb)
        memo[v] = lit
        return lit

    import sys
    sys.setrecursionlimit(max(10000, sys.getrecursionlimit()))
    o = aig.outputs[0]
    out.outputs = [build_var(o >> 1) ^ (o & 1)]
    return out.prune()


def verify(h: Hole, patch: Patch) -> Tuple[bool, int, int]:
    """Install and check exactly: (exact and within depth, wrong rows, gates)."""
    c = install(h, patch)
    if c is None:
        return False, -1, -1
    wrong = bin(c.simulate()[0] ^ h.tt).count("1")
    return (wrong == 0 and c.depth() <= h.depth_limit), wrong, c.num_gates


# ------------------------------------------------------------------------------------- enumeration
@dataclass
class Enumeration:
    patches: List[Patch]       # distinct valid patches (all, or a sample when truncated)
    n_distinct: int            # exact number of distinct valid patches, or -1 when truncated
    raw_valid: int             # valid enumerated candidates before deduplication
    rand_rate: float           # share of depth-legal candidates with exactly `size` gates that are valid
    ref_found: bool


def enumerate_patches(h: Hole, max_gates: Optional[int] = None, keep: int = 256, exact_limit: int = 20000,
                      rng: Optional[np.random.Generator] = None) -> Enumeration:
    """Every single-output patch with at most ``max_gates`` (default: the window size) non-degenerate AND
    gates over the available signals that meets the requirement and depth bound.

    Shapes covered (all single-root DAGs of up to 3 gates whose gates are all used): 0 gates (an existing
    signal), 1 gate, a 2-gate chain, and for 3 gates the chain, the balanced tree, and the shared shape
    g3 = AND(g2, g1) with g2 = AND(g1, s). A gate is degenerate (excluded) if its two inputs are the same
    variable, or its function equals constant 0 or one of its inputs on every row.
    ``keep`` caps the returned sample; ``exact_limit`` caps candidates canonicalised for the exact count.
    """
    rng = rng or np.random.default_rng(0)
    K = h.size if max_gates is None else max_gates
    mask = np.uint64(full_mask(h.aig.n))
    vals_all = h.aig.simulate_vars()
    av = np.asarray(h.avail, dtype=np.int64)
    lits = np.stack([2 * av, 2 * av + 1], 1).reshape(-1)               # (nl,)
    lv = np.array([vals_all[v] for v in av], dtype=np.uint64)
    vals = np.stack([lv, lv ^ mask], 1).reshape(-1)                      # (nl,)
    levs = np.repeat(np.array([h.levels[v] for v in av], dtype=np.int64), 2)
    care, req = np.uint64(h.care), np.uint64(h.req)
    bound = h.bound

    def ok(f):           # (f ^ req) & care == 0 for root positive / complemented: returns (pos, neg)
        return ((f ^ req) & care) == 0, (((f ^ mask) ^ req) & care) == 0

    fams = []            # (name, gate count, index arrays, pos-valid, neg-valid, level-ok)
    nl = len(lits)
    # 0 gates
    p0, n0 = ok(vals)
    fams.append(("lit", 0, (np.arange(nl),), p0 & (levs <= bound), np.zeros(nl, bool), levs <= bound))
    # 1-gate functions
    I, J = np.triu_indices(nl, 1)
    keep1 = (lits[I] >> 1) != (lits[J] >> 1)
    I, J = I[keep1], J[keep1]
    f1 = vals[I] & vals[J]
    nd1 = (f1 != 0) & (f1 != vals[I]) & (f1 != vals[J])
    I, J, f1 = I[nd1], J[nd1], f1[nd1]
    l1 = 1 + np.maximum(levs[I], levs[J])
    if K >= 1 and len(f1):
        p, n = ok(f1)
        fams.append(("g1", 1, (I, J), p & (l1 <= bound), n & (l1 <= bound), l1 <= bound))
    n1 = len(f1)
    v1 = np.stack([f1, f1 ^ mask], 1)                                     # (n1, 2) g1 / ~g1
    if K >= 2 and n1:
        # g2 = AND(±g1, lit)
        f2 = v1[:, :, None] & vals[None, None, :]                         # (n1, 2, nl)
        nd2 = (f2 != 0) & (f2 != v1[:, :, None]) & (f2 != vals[None, None, :])
        l2 = 1 + np.maximum(l1[:, None, None], levs[None, None, :])
        l2 = np.broadcast_to(l2, f2.shape)
        p, n = ok(f2)
        lok = (l2 <= bound) & nd2
        fams.append(("g2", 2, None, p & lok, n & lok, lok))
    if K >= 3 and n1:
        # chain: g3 = AND(±g2, lit2)
        v2 = np.stack([f2, f2 ^ mask], -1)                                # (n1, 2, nl, 2)
        f3 = v2[..., None] & vals                                         # (n1, 2, nl, 2, nl)
        nd3 = nd2[..., None, None] & (f3 != 0) & (f3 != v2[..., None]) & (f3 != vals)
        l3 = 1 + np.maximum(l2[..., None, None], levs)
        p, n = ok(f3)
        lok = (l3 <= bound) & nd3
        fams.append(("chain", 3, None, p & lok, n & lok, lok))
        # tree: g3 = AND(±g1a, ±g1b), a < b
        A, B = np.triu_indices(n1, 1)
        ft = v1[A][:, :, None] & v1[B][:, None, :]                        # (nt, 2, 2)
        ndt = (ft != 0) & (ft != v1[A][:, :, None]) & (ft != v1[B][:, None, :])
        lt = np.broadcast_to((1 + np.maximum(l1[A], l1[B]))[:, None, None], ft.shape)
        p, n = ok(ft)
        lok = (lt <= bound) & ndt
        fams.append(("tree", 3, (A, B), p & lok, n & lok, lok))
        # shared: g3 = AND(±g2, ±g1) with g2 = AND(±g1, lit)
        fs = v2[..., None] & v1[:, None, None, None, :]                   # (n1, 2, nl, 2, 2)
        nds = nd2[..., None, None] & (fs != 0) & (fs != v2[..., None]) & (fs != v1[:, None, None, None, :])
        ls = np.broadcast_to(l2[..., None, None] + 1, fs.shape)
        p, n = ok(fs)
        lok = (ls <= bound) & nds
        fams.append(("shared", 3, None, p & lok, n & lok, lok))

    def g(a, b):
        return (int(a), int(b))

    def build(name, flat_idx, neg, shape, extra):
        """Candidate index -> patch tuple (not canonical)."""
        N0 = 2 * NEW
        if name == "lit":
            return ((), int(lits[flat_idx]) ^ int(neg))
        if name == "g1":
            i = flat_idx
            return ((g(lits[I[i]], lits[J[i]]),), N0 + int(neg))
        idx = np.unravel_index(flat_idx, shape)
        if name == "g2":
            a, pa, l = idx
            return ((g(lits[I[a]], lits[J[a]]), g(N0 + pa, lits[l])), N0 + 2 + int(neg))
        if name == "chain":
            a, pa, l, pb, l2_ = idx
            return ((g(lits[I[a]], lits[J[a]]), g(N0 + pa, lits[l]), g(N0 + 2 + pb, lits[l2_])),
                    N0 + 4 + int(neg))
        if name == "tree":
            t, pa, pb = idx
            a, b = A[t], B[t]
            return ((g(lits[I[a]], lits[J[a]]), g(lits[I[b]], lits[J[b]]), g(N0 + pa, N0 + 2 + pb)),
                    N0 + 4 + int(neg))
        if name == "shared":
            a, pa, l, pb, pc = idx
            return ((g(lits[I[a]], lits[J[a]]), g(N0 + pa, lits[l]), g(N0 + 2 + pb, N0 + pc)), N0 + 4 + int(neg))
        raise ValueError(name)

    cands = []           # (family, flat index, neg, shape)
    raw_valid = 0
    exact_tot, legal_tot = 0, 0
    for name, ng, _, pv, nv, lok in fams:
        shape = pv.shape
        for neg, m in ((0, pv), (1, nv)):
            c = int(m.sum())
            raw_valid += c
            if c:
                cands.append((name, np.flatnonzero(m.reshape(-1)), neg, shape))
        if ng == K:
            exact_tot += int(pv.sum() + (nv.sum() if name != "lit" else 0))
            legal_tot += int(lok.sum()) * (1 if name == "lit" else 2)
    rand_rate = exact_tot / legal_tot if legal_tot else 0.0

    truncated = raw_valid > exact_limit
    chosen = []
    if truncated:
        sizes = np.array([len(c[1]) for c in cands], dtype=np.float64)
        draw = rng.choice(raw_valid, size=exact_limit, replace=False)
        offs = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
        for d in np.sort(draw):
            ci = int(np.searchsorted(offs, d, side="right") - 1)
            chosen.append((ci, int(d - offs[ci])))
    else:
        chosen = [(ci, k) for ci, c in enumerate(cands) for k in range(len(c[1]))]
    distinct = set()
    for ci, k in chosen:
        name, flat, neg, shape = cands[ci]
        distinct.add(canonical(*build(name, int(flat[k]), neg, shape, None)))
    ref = h.reference()
    ref_found = ref in distinct
    if truncated and not ref_found:
        ref_found = None          # unknown: not in the sample (checked by satisfies() instead)
    pl = sorted(distinct)
    if len(pl) > keep:
        pick = rng.choice(len(pl), size=keep, replace=False)
        pl = [pl[i] for i in sorted(pick)]
    return Enumeration(pl, -1 if truncated else len(distinct), raw_valid, rand_rate,
                       bool(ref_found) if ref_found is not None else satisfies(h, ref, vals_all))


# ------------------------------------------------------------------------------- minimum-cost patch sets
def local_cost_masks(h: Hole):
    """(req0, req1) of the hole: rows where the root must be 0 / 1 (the unified requirement's care rows)."""
    return h.care & ~h.req & full_mask(h.aig.n), h.req & h.care


def prune_signals(h: Hole, M: Optional[int], vals_all: Optional[List[int]] = None) -> List[int]:
    """The hole's available signals, or the M of them that best separate rows needing 0 from rows needing 1
    (``window_teacher.prune``'s distinguishing power ``|req1 & s| |req0 & ~s| + |req1 & ~s| |req0 & s|``; ties: the
    lower variable)."""
    if M is None or len(h.avail) <= int(M):
        return list(h.avail)
    vals_all = vals_all if vals_all is not None else h.aig.simulate_vars()
    mask = full_mask(h.aig.n)
    r0, r1 = local_cost_masks(h)

    def pc_(v):
        return int(v).bit_count()

    score = {v: pc_(r1 & vals_all[v]) * pc_(r0 & ~vals_all[v] & mask) + pc_(r1 & ~vals_all[v] & mask) * pc_(r0 & vals_all[v])
             for v in h.avail}
    keep = sorted(h.avail, key=lambda v: (-score[v], v))[:int(M)]
    return sorted(keep)


@dataclass
class BestSets:
    cur_cost: int                     # local cost of the root's current function
    min_cost: Dict[int, int]          # k -> least local cost of a patch of at most k gates
    sets: Dict[int, List[Patch]]      # k -> distinct patches of at most k gates at that cost (sampled to `keep`)
    n_match: Dict[int, int]           # k -> candidates at that cost before deduplication and sampling
    signals: List[int]                # operand variables used


def enumerate_best(h: Hole, max_gates: int = MAX_GATES, keep: int = 256, signals=None,
                   rng: Optional[np.random.Generator] = None, exact_limit: int = 20000, chunk: int = 32) -> BestSets:
    """For each gate budget k = 1..max_gates, the distinct patches of at most k gates whose local cost (rows required
    0 or 1 the root gets wrong, ``Requirement.cost`` without the neither rows) equals the least cost reachable with at
    most k gates, capped at ``keep`` (uniform sample when truncated), plus that least cost and the root's current
    cost. Shapes, degeneracy and depth rules are ``enumerate_patches``'; the validity test is replaced by the cost.
    ``signals`` (an int M, or a list of variables) restricts the operands (the pruned teacher)."""
    from ..graph.window_teacher import popcount64
    rng = rng or np.random.default_rng(0)
    n = h.aig.n
    mask_i = full_mask(n)
    mask = np.uint64(mask_i)
    vals_all = h.aig.simulate_vars()
    if signals is None or isinstance(signals, (int, np.integer)):
        av_l = prune_signals(h, signals, vals_all)
    else:
        av_l = sorted(int(v) for v in signals)
    av = np.asarray(av_l, dtype=np.int64)
    r0i, r1i = local_cost_masks(h)
    r0, r1 = np.uint64(r0i), np.uint64(r1i)
    cur_f = vals_all[h.root_var]
    cur_cost = (cur_f & r0i).bit_count() + (~cur_f & mask_i & r1i).bit_count()
    ks = list(range(1, max_gates + 1))
    if len(av) == 0:
        return BestSets(cur_cost, {k: 1 << 30 for k in ks}, {k: [] for k in ks}, {k: 0 for k in ks}, av_l)
    lits = np.stack([2 * av, 2 * av + 1], 1).reshape(-1)
    lv = np.array([vals_all[v] for v in av], dtype=np.uint64)
    vals = np.stack([lv, lv ^ mask], 1).reshape(-1)
    levs = np.repeat(np.array([h.levels[v] for v in av], dtype=np.int64), 2)
    bound = h.bound
    nl = len(lits)
    BIG = 1 << 30

    def cost(f):
        return popcount64(f & r0) + popcount64(~f & mask & r1)

    I, J = np.triu_indices(nl, 1)
    k1 = (lits[I] >> 1) != (lits[J] >> 1)
    I, J = I[k1], J[k1]
    f1 = vals[I] & vals[J]
    nd1 = (f1 != 0) & (f1 != vals[I]) & (f1 != vals[J])
    I, J, f1 = I[nd1], J[nd1], f1[nd1]
    l1 = 1 + np.maximum(levs[I], levs[J])
    n1 = len(f1)
    v1 = np.stack([f1, f1 ^ mask], 1) if n1 else np.zeros((0, 2), np.uint64)

    def pol_cost(f, ok):
        return np.where(ok[..., None], np.stack([cost(f), cost(f ^ mask)], -1), BIG)

    def families():
        """Yield (name, gates, offset of the first index, shape, cost (shape + (2,)) per root polarity; illegal = BIG).
        Literals have both polarities in the list already, so their second column is BIG."""
        c0 = np.where(levs <= bound, cost(vals), BIG)
        yield "lit", 0, 0, (nl,), np.stack([c0, np.full(nl, BIG)], -1)
        if max_gates >= 1 and n1:
            yield "g1", 1, 0, (n1,), pol_cost(f1, l1 <= bound)
        if max_gates >= 2 and n1:
            for s in range(0, n1, chunk):
                a = v1[s:s + chunk]
                la = l1[s:s + chunk]
                f2 = a[:, :, None] & vals[None, None, :]                              # (c, 2, nl)
                nd2 = (f2 != 0) & (f2 != a[:, :, None]) & (f2 != vals[None, None, :])
                l2 = np.broadcast_to(1 + np.maximum(la[:, None, None], levs[None, None, :]), f2.shape)
                yield "g2", 2, s, f2.shape, pol_cost(f2, nd2 & (l2 <= bound))
                if max_gates >= 3:
                    v2 = np.stack([f2, f2 ^ mask], -1)                                # (c, 2, nl, 2)
                    f3 = v2[..., None] & vals                                         # (c, 2, nl, 2, nl)
                    nd3 = nd2[..., None, None] & (f3 != 0) & (f3 != v2[..., None]) & (f3 != vals)
                    l3 = 1 + np.maximum(l2[..., None, None], levs)
                    yield "chain", 3, s, f3.shape, pol_cost(f3, nd3 & (l3 <= bound))
                    ac = np.arange(s, s + len(a))
                    g1b = v1[ac][:, None, None, None, :]
                    fs = v2[..., None] & g1b                                          # (c, 2, nl, 2, 2)
                    nds = nd2[..., None, None] & (fs != 0) & (fs != v2[..., None]) & (fs != g1b)
                    ls = np.broadcast_to(l2[..., None, None] + 1, fs.shape)
                    yield "shared", 3, s, fs.shape, pol_cost(fs, nds & (ls <= bound))
            if max_gates >= 3:
                for s in range(0, n1, chunk):
                    A = np.arange(s, min(n1, s + chunk))
                    B = np.arange(n1)
                    ft = v1[A][:, None, :, None] & v1[B][None, :, None, :]           # (c, n1, 2, 2)
                    nd = (ft != 0) & (ft != v1[A][:, None, :, None]) & (ft != v1[B][None, :, None, :])
                    lt = np.broadcast_to((1 + np.maximum(l1[A][:, None], l1[B][None, :]))[:, :, None, None], ft.shape)
                    upper = np.broadcast_to((A[:, None] < B[None, :])[:, :, None, None], ft.shape)
                    yield "tree", 3, s, ft.shape, pol_cost(ft, nd & (lt <= bound) & upper)

    best_g = {g: BIG for g in range(4)}
    cache = []                                         # costs fit 16 bits (at most 2^n rows; BIG -> 32767)
    for name, g, off, shape, c in families():
        if c.size:
            best_g[g] = min(best_g[g], int(c.min()))
            cache.append((name, g, off, shape, np.minimum(c, 32767).astype(np.int16)))
    min_k = {k: min(best_g[g] for g in range(0, k + 1)) for k in ks}
    thresholds = np.array(sorted(set(v for v in min_k.values() if v < BIG)), dtype=np.int64)
    matches = {k: [] for k in ks}                      # k -> list of (name, index rows, root negation)
    counts = {k: 0 for k in ks}
    if len(thresholds):
        for name, g, off, shape, c in cache:
            if int(c.min()) > int(thresholds[-1]):
                continue
            hit = np.isin(c, thresholds)
            if not hit.any():
                continue
            flat = np.flatnonzero(hit.reshape(-1))
            cc = c.reshape(-1)[flat]
            ii, neg = flat // 2, flat % 2
            for k in ks:
                if g > k:
                    continue
                sel = cc == min_k[k]
                if not sel.any():
                    continue
                counts[k] += int(sel.sum())
                idx = np.stack(np.unravel_index(ii[sel], shape), 1)
                if name != "lit" and name != "g1":
                    idx[:, 0] += off
                matches[k].append((name, idx, neg[sel]))
    N0 = 2 * NEW

    def gp(a, b):
        return (int(a), int(b))

    def build(name, ix, neg):
        if name == "lit":
            return ((), int(lits[ix[0]]))
        if name == "g1":
            i = ix[0]
            return ((gp(lits[I[i]], lits[J[i]]),), N0 + neg)
        if name == "g2":
            a, pa, l = ix
            return ((gp(lits[I[a]], lits[J[a]]), gp(N0 + pa, lits[l])), N0 + 2 + neg)
        if name == "chain":
            a, pa, l, pb, l2 = ix
            return ((gp(lits[I[a]], lits[J[a]]), gp(N0 + pa, lits[l]), gp(N0 + 2 + pb, lits[l2])), N0 + 4 + neg)
        if name == "shared":
            a, pa, l, pb, pc_ = ix
            return ((gp(lits[I[a]], lits[J[a]]), gp(N0 + pa, lits[l]), gp(N0 + 2 + pb, N0 + pc_)), N0 + 4 + neg)
        if name == "tree":
            a, b, pa, pb = ix
            return ((gp(lits[I[a]], lits[J[a]]), gp(lits[I[b]], lits[J[b]]), gp(N0 + pa, N0 + 2 + pb)), N0 + 4 + neg)
        raise ValueError(name)

    sets = {}
    for k in ks:
        ms = matches[k]
        if counts[k] <= exact_limit:
            rows = [(name, ix, ng) for name, idx, negs in ms for ix, ng in zip(idx, negs)]
        else:                                          # uniform sample of the matching candidates
            sizes = np.array([len(m[1]) for m in ms])
            offs = np.concatenate([[0], np.cumsum(sizes)])
            pick = np.sort(rng.choice(int(offs[-1]), size=exact_limit, replace=False))
            rows = []
            for d in pick:
                mi = int(np.searchsorted(offs, d, side="right") - 1)
                j = int(d - offs[mi])
                rows.append((ms[mi][0], ms[mi][1][j], ms[mi][2][j]))
        distinct = sorted({canonical(*build(name, tuple(int(v) for v in ix), int(ng))) for name, ix, ng in rows})
        if len(distinct) > keep:
            pick = rng.choice(len(distinct), size=keep, replace=False)
            distinct = [distinct[i] for i in sorted(pick)]
        sets[k] = distinct
    return BestSets(cur_cost, min_k, sets, counts, av_l)


def root_cost(h: Hole, patch: Patch, vals: Optional[List[int]] = None) -> Tuple[int, int]:
    """(local cost of the patch's root function, its level), from the tables alone (no installation)."""
    f, lev = patch_values(h, patch, vals)
    r0, r1 = local_cost_masks(h)
    m = full_mask(h.aig.n)
    return (f & r0).bit_count() + (~f & m & r1).bit_count(), lev
