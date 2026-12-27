"""A debugging loop on a whole-graph grid state, with an exact oracle for every stage. No training.

This is the conventional way a designer repairs a wrong circuit (error diagnosis and rectification):

* **detect**   simulate; the wrong rows are the error.
* **localize** pick one node to change: a live gate cell, or the output pointer.
* **specify**  the function that node must compute. On the rows where flipping the node flips the
               output (its observability), the value that makes the output right; every other row
               is don't-care.
* **patch**    build that function from signals already in the circuit (the inputs and live cells
               below the node): re-wire the node itself and, if needed, write new gates into cells
               the output does not read. Layers are respected, so depth stays within the grid.
* **verify**   simulate again.

The target is specified on every row the node can influence, so an exact patch at node g removes
exactly |error & observability(g)| wrong rows and breaks none (simulation is row-wise); a partial
patch removes at least the rows it targets. ``run_loop`` checks this bound after every solver patch
and counts violations; there should be none.

Every stage has a choice of strategy, so each can be swapped for a random, limited or learned one:

* localize: ``oracle`` (look ahead with the patch strategy, take the best gain per new gate),
  ``random`` (uniform over nodes that can fix at least one wrong row), ``output`` (always the
  output: rebuild the function from the signals present), ``model`` (the network's own wish to
  change the node, from ``ModelAdvisor``).
* patch: ``oracle`` (most wrong rows removed per new gate, within a budget: the exact fix at the node,
  or a fix of only the wrong rows in one half of the table, x_i = 0 or 1), ``rewire`` (only re-wire the chosen
  gate's two fan-ins or move the output pointer, no new gates; the best partial re-wire is kept when
  no exact one exists), ``model`` (the network's top choice for the chosen node's wires).

Truth tables are Python ints with row r at bit r (scalars: care rows, required values, errors) and, for
vectorized work, K = max(1, 2^n / 64) uint64 words per signal (word k holds rows 64k..64k+63), so any
number of inputs works; grids have one output. With n <= 6 (K = 1) every result is the same as the
original one-word version. Signals used by a patch are the inputs and *live* cells only; cells the output
does not read hold random functions and are treated as free space, never as signals, so their content
cannot help.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional

import numpy as np

from ..aig import pi_tables
from ..layered import Grid, decode

U64 = np.uint64
ZERO = U64(0)
SIMS = [0]                 # grid states simulated by ``Circuit.simulate`` in this process (compute accounting)


def popcount(v) -> np.ndarray:
    """Bit count of every element of a uint64 array (or a scalar)."""
    a = np.ascontiguousarray(np.asarray(v, dtype=U64))
    bits = np.unpackbits(a.reshape(-1).view(np.uint8)).reshape(-1, 64).sum(1)
    return bits.reshape(a.shape).astype(np.int64)


def pc(v) -> int:
    return int(v).bit_count()


def words_of(v: int, K: int) -> np.ndarray:
    """A non-negative int below 2^(64K) as (K,) uint64 words, low rows first."""
    return np.frombuffer(int(v).to_bytes(8 * K, "little"), dtype="<u8").astype(U64)


def int_of(w) -> int:
    """(K,) uint64 words back to an int."""
    return int.from_bytes(np.ascontiguousarray(w, dtype="<u8").tobytes(), "little")


def ints_of(rows) -> List[int]:
    """(N, K) uint64 words to N ints."""
    a = np.ascontiguousarray(rows, dtype="<u8")
    return [int.from_bytes(r.tobytes(), "little") for r in a]


# A patch is a tree: ("lit", cand) uses an existing signal; ("and", left, right, neg) is one AND gate
# (complemented when neg). Cost is the number of AND nodes.
def tree_cost(t) -> int:
    return 0 if t[0] == "lit" else 1 + tree_cost(t[1]) + tree_cost(t[2])


def tree_neg(t):
    return ("lit", t[1] ^ 1) if t[0] == "lit" else ("and", t[1], t[2], not t[3])


@dataclass
class Target:
    kind: str            # "cell" or "output"
    cell: int            # cell index 0..LW-1 (-1 for the output)
    layer: int           # layer of the node (L + 1 for the output)
    care: int            # rows where the node's value reaches the output
    req: int             # value the node must take on those rows
    gain: int            # wrong rows an exact patch here removes


@dataclass
class Plan:
    target: Target
    tree: Optional[tuple] = None         # exact or partial function to install
    gain: int = 0                        # wrong rows removed (exact: target.gain)
    new_gates: int = 0
    exact: bool = True
    slots: Optional[tuple] = None        # a direct two-wire re-wire (model patch)
    share: bool = False                  # place identical subtrees once (patches converted from shared AIG patches)


class Circuit:
    """One grid state (FULL mode: every cell computes) against one target table."""

    def __init__(self, grid: Grid, x, tt: int):
        if grid.m != 1 or grid.n > 12:
            raise ValueError("the debugging loop needs one output and at most 12 inputs")
        self.g = grid
        self.n, self.L, self.W = grid.n, grid.L, grid.W
        self.LW = grid.L * grid.W
        self.S = grid.num_src
        self.R = 1 << grid.n
        self.K = max(1, self.R // 64)                   # uint64 words per signal
        self.imask = (1 << self.R) - 1
        self.wmask = words_of(self.imask, self.K)
        self.tt = int(tt)
        self.ttw = words_of(self.tt, self.K)
        self.out_var = 2 * self.LW
        self.layer = grid.node_layer()[:self.S]
        self.pis = [int(p) for p in pi_tables(grid.n)]
        self.pisw = np.stack([words_of(p, self.K) for p in self.pis])
        self.x = np.asarray(x, dtype=np.int64).copy()
        if (self.x[:self.out_var] == grid.null).any():
            raise ValueError("FULL-mode states only: every cell must compute")
        self.refresh()

    def clone(self) -> "Circuit":
        """A copy with the same simulation (no new simulation is spent)."""
        c = object.__new__(Circuit)
        c.__dict__.update(self.__dict__)
        c.x = self.x.copy()
        c.wcols, c.wout, c.werr = self.wcols.copy(), self.wout.copy(), self.werr.copy()
        c.live = self.live.copy()
        return c

    def adopt(self, other: "Circuit") -> None:
        """Take over another copy's state and simulation."""
        self.x = other.x.copy()
        self.wcols, self.wout, self.werr = other.wcols.copy(), other.wout.copy(), other.werr.copy()
        self.out, self.err, self.wrong, self.live = other.out, other.err, other.wrong, other.live.copy()

    # One-word views for code written before multi-word tables (6 inputs or fewer only).
    @property
    def cols(self):
        return self.wcols[:, 0] if self.K == 1 else self.wcols

    @property
    def mask(self):
        return self.wmask[0] if self.K == 1 else self.wmask

    # ----------------------------------------------------------------- simulation
    def _pol(self, c):
        """(..., K) words: all ones where literal c is complemented."""
        return np.where((np.asarray(c) & 1)[..., None] == 1, self.wmask, ZERO).astype(U64)

    def simulate(self, x, flips: Optional[np.ndarray] = None):
        """(cols (C, S, K), out (C, K)) for C copies of state x, copy k with cell flips[k] complemented."""
        n, W = self.n, self.W
        C = 1 if flips is None else len(flips)
        SIMS[0] += C
        cols = np.zeros((C, self.S, self.K), dtype=U64)
        cols[:, 1:1 + n] = self.pisw
        for layer in range(self.L):
            a = x[2 * layer * W:2 * (layer + 1) * W:2]
            b = x[2 * layer * W + 1:2 * (layer + 1) * W:2]
            col = (cols[:, a >> 1] ^ self._pol(a)) & (cols[:, b >> 1] ^ self._pol(b))
            if flips is not None:
                hit = flips[:, None] == np.arange(layer * W, (layer + 1) * W)[None]
                col = col ^ np.where(hit[..., None], self.wmask, ZERO).astype(U64)
            cols[:, 1 + n + layer * W:1 + n + (layer + 1) * W] = col
        o = int(x[self.out_var])
        out = cols[:, o >> 1] ^ (self.wmask if o & 1 else ZERO)
        return cols, out

    def refresh(self):
        cols, out = self.simulate(self.x)
        self.wcols, self.wout = cols[0], out[0]
        self.werr = self.wout ^ self.ttw
        self.out = int_of(self.wout)
        self.err = int_of(self.werr)
        self.wrong = pc(self.err)
        self.live = self.live_cells()

    def live_cells(self) -> np.ndarray:
        live = np.zeros(self.LW, dtype=bool)
        stack = [int(self.x[self.out_var]) >> 1]
        while stack:
            c = stack.pop() - 1 - self.n
            if 0 <= c < self.LW and not live[c]:
                live[c] = True
                stack += [int(self.x[2 * c]) >> 1, int(self.x[2 * c + 1]) >> 1]
        return live

    def cell_node(self, c: int) -> int:
        return 1 + self.n + c

    def value(self, cand: int) -> int:
        """The table of literal ``cand`` as an int."""
        return int_of(self.wcols[cand >> 1]) ^ (self.imask if cand & 1 else 0)

    # ------------------------------------------------------------------- diagnosis
    def targets(self) -> List[Target]:
        """Every live cell and the output, with its care rows, required values and exact gain. Care and
        required values are the required-0/1 rows of the unified requirement (``requirement.from_flip``)."""
        res = []
        for c, r in self.requirements().items():
            if c < 0:
                continue
            res.append(Target("cell", c, c // self.W + 1, r.care, r.req, pc(r.care & self.err)))
        res.append(Target("output", -1, self.L + 1, self.imask, self.tt, self.wrong))
        return res

    def requirements(self) -> dict:
        """{cell: Requirement} for every live cell, and -1 for the output pointer (E071's unified rows)."""
        from .requirement import Requirement, from_flip
        live = np.flatnonzero(self.live)
        res = {}
        if len(live):
            _, flipped = self.simulate(self.x, live)
            outs = ints_of(flipped)
            for c, f in zip(live.tolist(), outs):
                res[c] = from_flip(int_of(self.wcols[1 + self.n + c]), self.out, f, self.tt, self.imask)
        # the output pointer: its required value is the target on every row
        res[-1] = Requirement(~self.tt & self.imask, self.tt, 0, 0, self.imask)
        return res

    def live_depth(self) -> int:
        """Logic depth of the live cone (AND levels on the longest input-to-output path)."""
        d = np.zeros(self.S, dtype=np.int64)
        for c in np.flatnonzero(self.live):
            a, b = int(self.x[2 * c]) >> 1, int(self.x[2 * c + 1]) >> 1
            d[1 + self.n + c] = 1 + max(d[a], d[b])
        return int(d[int(self.x[self.out_var]) >> 1])

    def live_functions(self) -> set:
        """Nontrivial functions (modulo complement) computed by live cells."""
        trivial = {0} | {min(p, p ^ self.imask) for p in self.pis}
        out = set()
        for c in np.flatnonzero(self.live):
            v = int_of(self.wcols[1 + self.n + c])
            k = min(v, v ^ self.imask)
            if k not in trivial:
                out.add(k)
        return out

    # -------------------------------------------------------------------- editing
    def readers(self, node: int) -> np.ndarray:
        return np.flatnonzero((self.x >> 1) == node)

    def free_cells(self) -> List[int]:
        return np.flatnonzero(~self.live).tolist()

    def stats(self):
        aig = decode(self.x, self.g)
        return {"gates": aig.num_gates, "depth": aig.depth(), "wrong": self.wrong}


class Solver:
    """Exact patch search for one circuit state: build a function on its care rows from the inputs and
    live cells, with new AND gates only when needed (fewest new gates within ``budget``)."""

    def __init__(self, circ: Circuit, budget: int, beam: int = 1, cap: Optional[int] = None,
                 builder: str = "greedy", signals: Optional[int] = 24):
        """``cap`` bounds the *window size* of a patch: the AND gates of its tree, counting the chosen gate
        itself when the target is a cell (a re-wire of both fan-ins is a 1-gate window; each new gate adds
        one). None leaves only ``budget`` (new gates), as in E054.

        ``builder`` (2026-11-19): ``greedy`` (default; the solver as in E054-E091) or ``enumerate``, under which
        ``best_plan`` also considers the cheapest patch of up to ``min(cap, 3)`` gates over the ``signals``
        best-separating literals (``window_teacher.least_cost_plans``: every 0-3-gate shape, rows may be traded) and
        keeps whichever plan has more rows fixed per new gate. The greedy targets (every reachable row, or the wrong
        rows of one input half while keeping every right row) miss most improving patches: at the heuristic's top 3
        roots of six-input split starts an exhaustive 3-gate search finds one at 0.67 of roots, the greedy solver at
        0.14 (docs/audit_2026-11-19/architecture_revision.md). Six inputs or fewer."""
        if builder not in ("greedy", "enumerate"):
            raise ValueError(f"unknown patch builder {builder}")
        if builder == "enumerate" and circ.K != 1:
            raise ValueError("the enumerating patch builder handles at most 6 inputs")
        self.c, self.budget, self.beam, self.cap = circ, budget, beam, cap
        self.builder, self.signals = builder, signals
        nodes = np.concatenate([np.arange(1, 1 + circ.n), 1 + circ.n + np.flatnonzero(circ.live)])
        cands = np.stack([2 * nodes, 2 * nodes + 1], 1).reshape(-1)
        lay = circ.layer[cands >> 1]
        order = np.argsort(lay, kind="stable")              # first match = lowest layer
        self.cands, self.lay = cands[order], lay[order]
        self.vals = circ.wcols[self.cands >> 1] ^ circ._pol(self.cands)     # (N, K) words
        self.memo = {}

    def w(self, v: int) -> np.ndarray:
        return words_of(v, self.c.K)

    def avail(self, lim: int):
        k = int(np.searchsorted(self.lay, lim, side="left"))
        return self.cands[:k], self.vals[:k], self.lay[:k]

    def lit(self, Q: int, C: int, lim: int, constants: bool = False):
        if constants:
            if Q & C == 0:
                return ("lit", 0)
            if Q & C == C:
                return ("lit", 1)
        cands, vals, _ = self.avail(lim)
        hit = np.flatnonzero((((vals ^ self.w(Q)) & self.w(C)) == 0).all(-1))
        return ("lit", int(cands[hit[0]])) if len(hit) else None

    def pair(self, Q: int, C: int, lim: int):
        """Two existing signals below ``lim`` whose AND equals Q on C, or None."""
        cands, vals, lay = self.avail(lim)
        on, off = self.w(Q & C), self.w(C & ~Q & self.c.imask)
        ok = np.flatnonzero(((on & ~vals) == 0).all(-1))      # a = 1 on every onset row
        if not len(ok):
            return None
        kill = (~vals[ok]) & off                                # offset rows a sets to 0
        cover = ((kill[:, None] | kill[None, :]) == off).all(-1)
        ij = np.argwhere(cover)
        if not len(ij):
            return None
        depth = np.maximum(lay[ok][ij[:, 0]], lay[ok][ij[:, 1]])
        i, j = ij[int(np.argmin(depth))]
        return ("and", ("lit", int(cands[ok[i]])), ("lit", int(cands[ok[j]])), False)

    def solve(self, Q: int, C: int, lim: int, budget: int, constants: bool = False):
        """Fewest-gate tree computing Q on C whose top sits below layer ``lim`` (None if none found)."""
        mask = self.c.imask
        Q &= C
        key = (Q, C, lim, budget, constants)
        if key in self.memo:
            return self.memo[key]
        best = self.lit(Q, C, lim, constants)
        if best is None and budget >= 1 and lim >= 2:
            for neg in (False, True):
                f = (C & ~Q & mask) if neg else Q
                p = self.pair(f, C, lim - 1)
                if p is not None:
                    best = p if not neg else tree_neg(p)
                    break
            if best is None and budget >= 2:
                best = self._decompose(Q, C, lim, budget)
        self.memo[key] = best
        return best

    def _decompose(self, Q, C, lim, budget):
        """AND (or OR) of one existing signal and a smaller sub-problem; Shannon split as a last resort."""
        mask = self.c.imask
        best, best_cost = None, 1 << 30
        cands, vals, _ = self.avail(lim - 1)
        for neg in (False, True):
            f = (C & ~Q & mask) if neg else Q
            on, off = f & C, C & ~f & mask
            cover = ((self.w(on) & ~vals) == 0).all(-1)
            kill = popcount((~vals) & self.w(off)).sum(-1) * cover
            if not len(kill) or kill.max() == 0:
                continue
            for i in np.argsort(-kill, kind="stable")[:self.beam]:
                if kill[i] == 0:
                    break
                a = int_of(vals[i])
                sub = self.solve(on, on | (off & a), lim - 1, budget - 1)
                if sub is not None and 1 + tree_cost(sub) < best_cost:
                    t = ("and", ("lit", int(cands[i])), sub, neg)
                    best, best_cost = t, 1 + tree_cost(sub)
        if best is None and budget >= 3:
            best = self._shannon(Q, C, lim, budget)
        return best

    def _shannon(self, Q, C, lim, budget):
        mask, n = self.c.imask, self.c.n
        splits = [(abs(pc(C & int(p)) - pc(C & ~int(p) & mask)), i) for i, p in enumerate(self.c.pis)
                  if C & int(p) and C & ~int(p) & mask]
        if not splits:
            return None
        i = min(splits)[1]
        xi = int(self.c.pis[i])
        t1 = self.solve(Q & xi, C, lim - 1, budget - 2)
        if t1 is None:
            return None
        t0 = self.solve(Q & ~xi & mask, C, lim - 1, budget - 1 - tree_cost(t1))
        if t0 is None:
            return None
        return ("and", tree_neg(t1), tree_neg(t0), True)    # t1 OR t0

    # ------------------------------------------------------------ per-target plans
    def exact_plan(self, t: Target, allow_new: bool = True) -> Optional[Plan]:
        budget = self.budget if allow_new else 0
        cap = 1 << 30 if self.cap is None else int(self.cap)
        if t.kind == "output":
            tree = self.solve(t.req, t.care, self.c.L + 1, min(budget, cap), constants=True)
            if tree is None:
                return None
            return Plan(t, tree, t.gain, tree_cost(tree))
        # the gate itself is the top AND: no new gate for a literal or a two-signal re-wire
        tree = self.solve(t.req, t.care, t.layer + 1, min(budget + 1, cap))
        if tree is None:
            return None
        cost = max(tree_cost(tree) - 1, 0)
        if not allow_new and cost > 0:
            return None
        return Plan(t, tree, t.gain, cost)

    def best_plan(self, t: Target) -> Optional[Plan]:
        """The oracle patch at one node: the exact fix of every wrong row it can reach, or a partial fix of
        only the wrong rows inside one half of the table (x_i = 0 or 1), whichever removes the most wrong
        rows per new gate. A partial fix keeps every right row right and leaves the other wrong rows
        don't-care, so it removes at least the rows it targets."""
        best = self.exact_plan(t)
        mask, err = self.c.imask, self.c.err
        reach, keep = t.care & err, t.care & ~err & mask
        score = lambda p: (p.gain / (1 + p.new_gates), p.gain)      # noqa: E731
        for p in self.c.pis:
            for half in (int(p), ~int(p) & mask):
                fix = reach & half
                if fix == 0 or fix == reach:
                    continue
                sub = Target(t.kind, t.cell, t.layer, keep | fix, t.req & (keep | fix), pc(fix))
                cand = self.exact_plan(sub)
                if cand is not None and (best is None or score(cand) > score(best)):
                    best = cand
        if self.builder == "enumerate":
            from .window_teacher import least_cost_plans
            for cand in least_cost_plans(self.c, t, self.cap, self.signals, self.budget):
                if best is None or score(cand) > score(best):
                    best = cand
        return best

    def best_rewire(self, t: Target) -> Optional[Plan]:
        """Best partial re-wire of the chosen node with no new gates (net wrong rows removed > 0)."""
        mask, wmask = self.c.imask, self.c.wmask
        req, care = self.w(t.req), self.w(t.care)
        if t.kind == "output":
            cands, vals, _ = self.avail(self.c.L + 1)
            vals = np.concatenate([np.zeros((1, self.c.K), dtype=U64), wmask[None], vals])
            cands = np.concatenate([[0, 1], cands])
            agree = popcount(~(vals ^ req) & care).sum(-1)
            now = pc(t.care) - t.gain
            k = int(np.argmax(agree))
            if agree[k] - now <= 0:
                return None
            return Plan(t, ("lit", int(cands[k])), int(agree[k] - now), 0, exact=False)
        cands, vals, _ = self.avail(t.layer)
        andv = vals[:, None] & vals[None, :]
        cur = int_of(self.c.wcols[self.c.cell_node(t.cell)])
        now = pc(~(cur ^ t.req) & t.care & mask)
        best = None
        for neg in (False, True):
            v = (~andv & wmask) if neg else andv
            agree = popcount(~(v ^ req) & care).sum(-1)
            i, j = np.unravel_index(int(np.argmax(agree)), agree.shape)
            g = int(agree[i, j]) - now
            if g > 0 and (best is None or g > best.gain):
                best = Plan(t, ("and", ("lit", int(cands[i])), ("lit", int(cands[j])), neg), g, 0, exact=False)
        return best


def apply_plan(circ: Circuit, plan: Plan) -> bool:
    """Install a plan in place. Returns False (state unchanged) if there is no room for new gates."""
    x0 = circ.x.copy()
    free = sorted(circ.free_cells(), key=lambda c: c // circ.W)
    used = set()
    memo = {} if plan.share else None

    def place(tree, lim):
        """Materialize a tree below layer ``lim``; return its candidate literal or None."""
        if tree[0] == "lit":
            return tree[1]
        if memo is not None and (tree[1], tree[2]) in memo:
            lit = memo[(tree[1], tree[2])]
            if lit is not None and int(circ.layer[lit >> 1]) < lim:
                return lit ^ int(tree[3])
        a, b = place(tree[1], lim), place(tree[2], lim)
        if a is None or b is None:
            return None
        lo = max(int(circ.layer[a >> 1]), int(circ.layer[b >> 1]))
        for c in free:
            layer = c // circ.W + 1
            if c not in used and lo < layer < lim:
                used.add(c)
                circ.x[2 * c], circ.x[2 * c + 1] = a, b
                if memo is not None:
                    memo[(tree[1], tree[2])] = 2 * circ.cell_node(c)
                return 2 * circ.cell_node(c) + int(tree[3])
        return None

    t = plan.target
    if plan.slots is not None:                              # a direct two-wire re-wire (model patch)
        if t.kind == "output":
            circ.x[circ.out_var] = plan.slots[0]
        else:
            circ.x[2 * t.cell], circ.x[2 * t.cell + 1] = plan.slots
    elif t.kind == "output":
        lit = place(plan.tree, circ.L + 1)
        if lit is None:
            circ.x = x0
            return False
        circ.x[circ.out_var] = lit
    else:
        node = circ.cell_node(t.cell)
        tree = plan.tree
        if tree[0] == "lit":                                # the gate is not needed: readers take the signal
            rd = circ.readers(node)
            circ.x[rd] = tree[1] ^ (circ.x[rd] & 1)
        else:
            a, b = place(tree[1], t.layer), place(tree[2], t.layer)
            if a is None or b is None:
                circ.x = x0
                return False
            circ.x[2 * t.cell], circ.x[2 * t.cell + 1] = a, b
            if tree[3]:                                     # the gate holds the complement; readers invert
                circ.x[circ.readers(node)] ^= 1
    circ.refresh()
    return True


# ------------------------------------------------------------------------ the loop
LOCALIZE = ("oracle", "random", "output", "model", "heuristic", "ranker")
PATCH = ("oracle", "rewire", "model", "learned")


@dataclass
class LoopResult:
    exact: bool
    steps: int               # accepted changes
    attempts: int            # plans tried (including failed or rejected ones)
    wrong_curve: List[int]
    new_gates: int           # gates written into free cells, summed over accepted patches
    violations: int          # exact patches whose gain differed from the prediction (should be 0)
    stuck: bool


def min_window(circ: Circuit, plan: Plan, budget: int, beam: int = 1) -> int:
    """Smallest window cap at which the solver still finds an exact patch for the plan's own target rows
    (at most the plan's own size; -1 for model re-wires). ``circ`` is the state before the change."""
    if plan.tree is None:
        return -1
    size = tree_cost(plan.tree)
    for cap in range(0, size):
        if Solver(circ, budget, beam, cap=cap).exact_plan(plan.target) is not None:
            return cap
    return size


def run_loop(circ: Circuit, localize: str, patch: str, max_steps: int, budget: int,
             rng: np.random.Generator, advisor: Optional[Callable] = None, beam: int = 1,
             trace: Optional[list] = None, cap: Optional[int] = None, rounds: Optional[list] = None,
             proposer: Optional[Callable] = None, scorer: Optional[Callable] = None,
             proposals: Optional[dict] = None, commit: str = "verified", sideways: Optional[dict] = None,
             pair: Optional[dict] = None, cleanup: Optional[dict] = None, stats: Optional[dict] = None,
             min_size: bool = True, solver: Optional[dict] = None, cap_schedule: Optional[list] = None) -> LoopResult:
    """Repair ``circ`` in place. ``advisor(circ)`` returns (keep_prob (V,), top_choice (V,)) for the
    ``model`` strategies: the network's probability of every wire's current value, and its top value.
    ``trace``, if given, receives one dict per accepted change: where it was made (kind, layer), its care
    rows, the wrong rows it removed, new gates, whether it was a partial patch, and live cells it freed.

    ``cap`` bounds every patch's window size (``Solver``); ``heuristic`` localization tries live gates by the
    wrong rows their observability covers (ties: the shallower), then the output. ``rounds``, if given,
    receives one dict per round (E067): wrong rows, live gates and depth after it, the window size and new
    gates of the accepted change, the smallest window that would have sufficed, simulations used, and, for
    the round that stalls, why (``cap``: a larger window exists; ``placement``: a patch found no free cells
    in the layers it needs; ``rejected``: proposals did not help; ``no_window``: nothing improves even
    uncapped).

    Fixing-program options (each off by default; off reproduces the loop above exactly):

    * ``localize="ranker"`` orders roots by ``scorer(circ, targets) -> scores`` (highest first), then tries them
      in turn like ``heuristic``.
    * ``patch="learned"``, ``proposals={"M": .., "K": ..}`` or ``commit="raw"`` run the proposal loop of
      ``loop_variants.run_proposals``: per round the top M roots, K proposals each from
      ``proposer(circ, roots, K) -> [[Plan, ...] per root]`` (or the oracle patch), every proposal installed on a
      copy and simulated, the best rows-fixed-per-new-gate committed if it lowers the wrong rows; ``commit="raw"``
      installs the top root's first proposal with no check.
    * ``sideways`` ({max_rows_worse, max_moves}): at a stall, an edit that worsens the wrong rows by at most
      ``max_rows_worse`` and changes a live gate's function; the best state seen is returned.
    * ``pair`` ({top, keep}): at a stall, a joint re-wiring of two roots scored by ``requirement.joint_pass``.
    * ``cleanup`` ({}): after every accepted edit, gates replaced by an existing signal or one gate over existing
      signals at no higher local cost when that leaves fewer live gates.
    * ``stats`` (dict) accumulates counters of these options; ``min_size=False`` skips the per-round smallest
      sufficient window (an extra search).
    * ``solver`` (2026-11-19; dict of ``Solver`` options, e.g. ``{"builder": "enumerate", "signals": 16}``): the
      oracle patch's builder, here and in the proposal loop. None is the greedy solver.
    * ``cap_schedule`` (2026-11-19; e.g. ``[3, 4, 6]``, this loop only, replaces ``cap``): every round starts at the
      first cap; when no root improves at a cap, the round is retried at the next one before stall moves or a stall;
      after an accepted edit the next round starts at the first cap again. Small patches are used whenever they
      suffice, larger windows only where they are needed (``stats["escalations"]`` counts the retries). None keeps
      ``cap`` throughout."""
    if localize not in LOCALIZE or patch not in PATCH:
        raise ValueError(f"unknown strategy {localize}/{patch}")
    if "model" in (localize, patch) and advisor is None:
        raise ValueError("model strategies need an advisor")
    if localize == "ranker" and scorer is None:
        raise ValueError("ranker localization needs a scorer")
    if patch == "learned" or proposals is not None or commit != "verified":
        from .loop_variants import run_proposals
        if patch == "learned" and proposer is None:
            raise ValueError("learned patches need a proposer")
        if cap_schedule:
            raise ValueError("cap_schedule is an option of the search loop, not of the proposal loop")
        return run_proposals(circ, localize, patch, max_steps, budget, rng, cap=cap, rounds=rounds,
                             proposer=proposer, scorer=scorer, proposals=proposals or {}, commit=commit, stats=stats,
                             sideways=sideways, pair=pair, cleanup=cleanup, solver=solver)
    variants = sideways or pair or cleanup
    if variants:
        from . import loop_variants as LV
    stats = {} if stats is None else stats
    best_seen = (circ.wrong, int(circ.live.sum()), circ.x.copy()) if sideways else None
    moves = 0
    sopts = dict(solver or {})
    caps = [int(v) for v in cap_schedule] if cap_schedule else [cap]
    level = 0                                               # index into ``caps`` for this round
    curve, steps, attempts, new_gates, violations, stuck = [circ.wrong], 0, 0, 0, 0, False
    while circ.wrong and steps < max_steps:
        if level == 0:                                      # an escalated retry counts in the same round's sims
            sims0 = SIMS[0]
        planned, misplaced = False, False
        cap = caps[level]
        solver = Solver(circ, budget, beam, cap=cap, **sopts)
        targets = [t for t in circ.targets() if t.gain > 0]
        advice = advisor(circ) if advisor is not None and "model" in (localize, patch) else None

        def plan_for(t):
            if patch == "oracle":
                return solver.best_plan(t)
            if patch == "rewire":
                return solver.exact_plan(t, allow_new=False) or solver.best_rewire(t)
            keep, top = advice
            if t.kind == "output":
                new = (int(top[circ.out_var]),)
                if new[0] == circ.x[circ.out_var]:
                    return None
            else:
                new = (int(top[2 * t.cell]), int(top[2 * t.cell + 1]))
                if new == (circ.x[2 * t.cell], circ.x[2 * t.cell + 1]):
                    return None
            return Plan(t, None, 0, 0, exact=False, slots=new)

        if localize == "output":
            order = [t for t in targets if t.kind == "output"]
        elif localize == "heuristic":
            cells = sorted((t for t in targets if t.kind == "cell"), key=lambda t: (-t.gain, t.layer, t.cell))
            order = cells + [t for t in targets if t.kind == "output"]
        elif localize == "ranker":
            sc = np.asarray(scorer(circ, targets), dtype=np.float64)
            order = [targets[i] for i in sorted(range(len(targets)), key=lambda i: (-sc[i], i))]
        elif localize == "random":
            order = [targets[i] for i in rng.permutation(len(targets))]
        elif localize == "model":
            keep = advice[0]

            def wish(t):
                if t.kind == "output":
                    return 1 - keep[circ.out_var]
                return 1 - min(keep[2 * t.cell], keep[2 * t.cell + 1])
            order = sorted(targets, key=lambda t: -wish(t))
        else:                                               # oracle: best gain per new gate
            scored = []
            for t in targets:
                attempts += 1
                p = plan_for(t)
                if p is not None:
                    scored.append((p.gain / (1 + p.new_gates), p.gain, -p.new_gates, -len(scored), p))
            order = [s[-1] for s in sorted(scored, reverse=True)]

        done = False
        if localize == "oracle" and order:
            planned = True
        for item in order:
            if localize != "oracle":
                attempts += 1
                item = plan_for(item)
                if item is None:
                    continue
                planned = True
            before = circ.wrong
            x0 = circ.x.copy()
            live0 = circ.live.copy()
            if not apply_plan(circ, item):
                misplaced = True
                continue
            if item.exact and item.slots is None:          # solver patches: a guaranteed lower bound
                if circ.wrong > before - item.gain:
                    violations += 1
            elif circ.wrong >= before:                      # verify: reject a change that does not help
                circ.x = x0
                circ.refresh()
                continue
            new_gates += item.new_gates
            steps += 1
            curve.append(circ.wrong)
            if trace is not None:
                t = item.target
                trace.append({"kind": t.kind, "layer": t.layer, "care": pc(t.care), "removed": before - circ.wrong,
                              "new_gates": item.new_gates, "partial": not item.exact,
                              "freed": int((live0 & ~circ.live).sum())})
            if cleanup:
                LV.cleanup_pass(circ, stats)
            if rounds is not None:
                size = tree_cost(item.tree) if item.tree is not None else -1
                rounds.append({"wrong": circ.wrong, "live": int(circ.live.sum()), "depth": circ.live_depth(),
                               "size": size, "new_gates": item.new_gates,
                               "min_size": (min_window(Circuit(circ.g, x0, circ.tt), item, budget, beam)
                                            if min_size else -1),
                               "sims": SIMS[0] - sims0, "stall": ""})
            done = True
            break
        if not done and level + 1 < len(caps):              # cap_schedule: retry the round with a larger window
            level += 1
            stats["escalations"] = stats.get("escalations", 0) + 1
            continue
        level = 0
        if not done and (sideways or pair):
            moved = None
            if sideways and moves < int(sideways.get("max_moves", 5)):
                moved = LV.sideways_move(circ, int(sideways.get("max_rows_worse", 2)), stats)
            elif pair:
                moved = LV.pair_move(circ, int(pair.get("top", 10)), int(pair.get("keep", 32)), stats)
            if moved is not None:
                moves += 1
                steps += 1
                curve.append(circ.wrong)
                if cleanup:
                    LV.cleanup_pass(circ, stats)
                if rounds is not None:
                    rounds.append({"wrong": circ.wrong, "live": int(circ.live.sum()), "depth": circ.live_depth(),
                                   "size": -1, "new_gates": int(moved), "min_size": -1, "sims": SIMS[0] - sims0,
                                   "stall": ""})
                done = True
        if best_seen is not None and (circ.wrong, int(circ.live.sum())) < best_seen[:2]:
            best_seen = (circ.wrong, int(circ.live.sum()), circ.x.copy())
        if not done:
            stuck = True
            if rounds is not None:
                if misplaced:
                    why = "placement"
                elif planned:
                    why = "rejected"
                elif cap is not None and _uncapped_exists(circ, targets, budget, beam, patch):
                    why = "cap"
                else:
                    why = "no_window"
                rounds.append({"wrong": circ.wrong, "live": int(circ.live.sum()), "depth": circ.live_depth(),
                               "size": -1, "new_gates": 0, "min_size": -1, "sims": SIMS[0] - sims0, "stall": why})
            break
    if best_seen is not None and (circ.wrong, int(circ.live.sum())) > best_seen[:2]:
        circ.x = best_seen[2]
        circ.refresh()
        stats["restored_best"] = stats.get("restored_best", 0) + 1
    if sideways or pair:
        stats["moves"] = stats.get("moves", 0) + moves
    return LoopResult(circ.wrong == 0, steps, attempts, curve, new_gates, violations, stuck)


def _uncapped_exists(circ: Circuit, targets, budget: int, beam: int, patch: str) -> bool:
    if patch != "oracle":
        return False
    s = Solver(circ, budget, beam)
    return any(s.best_plan(t) is not None for t in targets)


class ModelAdvisor:
    """The network's view of a state, for the ``model`` strategies: one forward pass at the last sampler
    step with the state itself as the feedback guess. Returns (probability of every wire's current value,
    every wire's top legal value)."""

    def __init__(self, net, grid: Grid, steps: int, device):
        import torch
        from .grid import GridSpec, allowed_mask, FULL
        self.torch, self.net, self.grid, self.steps, self.device = torch, net, grid, steps, device
        self.spec = GridSpec.build(grid, device)
        self.on = torch.ones(1, grid.L, grid.W, dtype=torch.bool, device=device)
        self.allowed = allowed_mask(self.spec, self.on, FULL, False)

    def __call__(self, circ: Circuit):
        torch = self.torch
        from .flow import masked_logits
        g = self.grid
        x = torch.from_numpy(circ.x[None]).to(self.device)
        bits = [(int(circ.tt) >> r) & 1 for r in range(circ.R)]
        tt = torch.tensor(bits, dtype=torch.bool, device=self.device).view(1, 1, -1)
        t = torch.full((1,), (self.steps - 1) / self.steps, device=self.device)
        budget = torch.full((1,), g.L, dtype=torch.long, device=self.device)
        fb = x if self.net.cfg.feedback != "none" else None
        with torch.no_grad():
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                logits = self.net(self.spec, x, self.on, tt, t, budget, guess=fb)
            lg = masked_logits(logits, self.allowed)[0]
            p = lg.softmax(-1)
            keep = p.gather(1, x[0][:, None])[:, 0]
        return keep.float().cpu().numpy(), lg.argmax(-1).cpu().numpy()


def empty_start(grid: Grid, x, tt: int) -> np.ndarray:
    """``x`` with the output moved to the best constant or input literal, so no cell is live."""
    c = Circuit(grid, x, tt)
    cands = [0, 1] + [2 * (1 + i) + p for i in range(grid.n) for p in (0, 1)]
    wrong = [pc(c.value(k) ^ c.tt) for k in cands]
    y = c.x.copy()
    y[c.out_var] = cands[int(np.argmin(wrong))]
    return y


def live_aig(circ: Circuit):
    """The live cone of the output as an AIG, gates in layer order. Returns (aig, cand_of_var, var_of_cell):
    ``cand_of_var[v]`` is the grid candidate literal (positive polarity) that carries AIG variable v (0 for the
    constant, ``2 * (1 + i)`` for input i, ``2 * node`` for a cell), and ``var_of_cell`` maps a live cell to its
    variable. The AIG's output computes the circuit's output."""
    from ..aig import AIG
    n = circ.n
    aig = AIG(n)
    cand = [0] + [2 * (1 + i) for i in range(n)]
    lit_of = {0: 0}
    for i in range(n):
        lit_of[1 + i] = 2 * (1 + i)
    var_of_cell = {}
    for c in np.flatnonzero(circ.live).tolist():          # cell index order is layer order
        a, b = int(circ.x[2 * c]), int(circ.x[2 * c + 1])
        lit = aig.add_and(lit_of[a >> 1] ^ (a & 1), lit_of[b >> 1] ^ (b & 1))
        node = circ.cell_node(c)
        lit_of[node] = lit
        cand.append(2 * node)
        var_of_cell[c] = lit >> 1
    o = int(circ.x[circ.out_var])
    aig.outputs = [lit_of[o >> 1] ^ (o & 1)]
    return aig, np.asarray(cand, np.int64), var_of_cell
