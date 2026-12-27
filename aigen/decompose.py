"""Decomposition with choices (E102; docs/DESIGN_NOTE.md §8 item 2).

A node is a function f (a table over all n inputs) and its care rows. The root is the target with every row cared
for. At a node, before any choice:

* if a signal with f's exact table already exists (either polarity), it is reused (no gate; ``Builder`` does this
  everywhere);
* with ``care_reuse``, any existing signal that agrees with f on the node's care rows is reused instead. A Shannon
  cofactor only matters on its own half of the rows (where the split input takes its value), so a signal that matches
  there but differs elsewhere serves. This is the don't-care idea of the design note for Shannon splits.

Otherwise the node is a **decision**, with these options:

* ``("leaf",)``, if f depends on at most 4 inputs: the library circuit of f's NPN class (``leaf_circuit``),
  placed on those inputs;
* ``("split", i)`` for every input f depends on: f = x_i ? f|x_i=1 : f|x_i=0, the two cofactors as child nodes whose
  care rows are the parent's restricted to x_i = 1 and x_i = 0, joined by a multiplexer (gates reused by function).

Options are listed leaf first, then splits from the highest input down; the **fixed rule** takes the first, so it
stops at a leaf as soon as the support allows and otherwise splits on the highest input, as the library split does.

Decisions are numbered in the order the recursion meets them (high cofactor before low). A *plan* fixes the first k
decisions; the rest follow the fixed rule. The recursion is deterministic, so replaying a plan meets the same first k
decision points. ``search`` runs a beam over plans, scoring each by its finished circuit: with key ``"gates"`` fewest
gates, then least depth (E102); with key ``"depth"`` least depth, then fewest gates (E103). Width 1 is greedy with a
fixed-rule rollout; width 0 is the fixed rule alone. The fixed rule's own circuit is always a candidate, so search
never returns a worse key than the rule with the same reuse setting.

Every circuit is checked by exact simulation before it is returned.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Sequence, Tuple

from .aig import AIG, pi_tables
from .eval.constructions import Builder, cofactors

LEAF_N = 4
Option = Tuple


def support(f: int, n: int) -> List[int]:
    """Inputs the table f depends on, ascending."""
    out = []
    for i in range(n):
        hi, lo = cofactors(f, i, n)
        if hi != lo:
            out.append(i)
    return out


def leaf_table(f: int, sup: Sequence[int], n: int) -> Tuple[int, List[int]]:
    """f, which depends only on the inputs in ``sup`` (at most 4), as a 4-input table: input j of the leaf is
    ``vars_[j]``; ``sup`` comes first, padded with inputs f does not read."""
    if len(sup) > LEAF_N or n < LEAF_N:
        raise ValueError("a leaf needs at most 4 inputs of support and n >= 4")
    vars_ = list(sup) + [i for i in range(n) if i not in sup][:LEAF_N - len(sup)]
    g = 0
    for r4 in range(1 << LEAF_N):
        r = 0
        for j, v in enumerate(vars_):
            if (r4 >> j) & 1:
                r |= 1 << v
        if (f >> r) & 1:
            g |= 1 << r4
    return g, vars_


@dataclass
class Result:
    aig: AIG
    gates: int
    depth: int
    decisions: List[Option]            # option taken at each decision point, in order
    offered: List[List[Option]]        # options available at each decision point

    @property
    def key(self) -> Tuple[int, int]:
        return self.gates, self.depth


class Decomposer:
    def __init__(self, n: int, leaf_circuit: Callable[[int], AIG], care_reuse: bool):
        self.n, self.leaf_circuit, self.care_reuse = n, leaf_circuit, care_reuse

    def run(self, t: int, plan: Sequence[Option] = ()) -> Result:
        n = self.n
        b = Builder(n)
        mask = b.mask
        pis = pi_tables(n)
        decisions: List[Option] = []
        offered: List[List[Option]] = []

        def reuse(f: int, care: int):
            if f in b.known:
                return b.known[f], f
            if self.care_reuse:
                for s, lit in b.known.items():
                    if not ((s ^ f) & care):
                        return lit, s
            return None

        def place_leaf(f: int, sup: List[int]):
            g, vars_ = leaf_table(f, sup, n)
            c = self.leaf_circuit(g)
            sig = [b.const(False)] + [b.pi(v) for v in vars_]

            def lit(l):
                s = sig[l >> 1]
                return b.inv(s) if l & 1 else s

            for x, y in c.gates:
                sig.append(b.and_(lit(x), lit(y)))
            return lit(c.outputs[0])

        def rec(f: int, care: int):
            r = reuse(f, care)
            if r is not None:
                return r
            sup = support(f, n)                  # at least 2 inputs: constants and literals are always known
            opts: List[Option] = ([("leaf",)] if len(sup) <= LEAF_N else []) + [("split", i) for i in reversed(sup)]
            k = len(decisions)
            o = tuple(plan[k]) if k < len(plan) else opts[0]
            if o not in opts:
                raise ValueError(f"decision {k}: option {o} not offered ({opts}); the plan does not replay")
            decisions.append(o)
            offered.append(opts)
            if o[0] == "leaf":
                return place_leaf(f, sup)
            i = o[1]
            hi, lo = cofactors(f, i, n)
            h = rec(hi, care & pis[i])
            lo_sig = rec(lo, care & (mask ^ pis[i]))
            return b.mux(b.pi(i), h, lo_sig)

        out = rec(t, mask)
        b.aig.outputs = [out[0]]
        a = b.aig.prune()
        if a.simulate() != [t]:
            raise RuntimeError("a decomposition circuit does not compute its table")
        return Result(a, a.num_gates, a.depth(), decisions, offered)


KEYS: Dict[str, Callable[[Result], Tuple[int, int]]] = {
    "gates": lambda r: (r.gates, r.depth),
    "depth": lambda r: (r.depth, r.gates),
}


def search(dec: Decomposer, t: int, width: int, key: str = "gates") -> Tuple[Result, int]:
    """(best result, circuits built). Beam of ``width`` plans over decision points, each scored by ``KEYS[key]`` of
    its finished circuit with the fixed rule after the plan; width 0 returns the fixed rule's circuit."""
    kf = KEYS[key]
    cache: Dict[tuple, Result] = {}

    def ev(plan: tuple) -> Result:
        if plan not in cache:
            cache[plan] = dec.run(t, plan)
        return cache[plan]

    best = ev(())
    if width <= 0:
        return best, len(cache)
    beam: List[tuple] = [()]
    d = 0
    while beam:
        cands: Dict[tuple, Result] = {}
        for plan in beam:
            r = ev(plan)
            if d >= len(r.offered):
                continue
            for o in r.offered[d]:
                p2 = plan + (o,)
                if p2 not in cache and o == r.decisions[d]:
                    cache[p2] = r                # the rule's own choice: same circuit
                cands[p2] = ev(p2)
        if not cands:
            break
        ranked = sorted(cands.items(), key=lambda kv: (kf(kv[1]), kv[0]))
        if kf(ranked[0][1]) < kf(best):
            best = ranked[0][1]
        beam = [p for p, _ in ranked[:width]]
        d += 1
    return best, len(cache)
