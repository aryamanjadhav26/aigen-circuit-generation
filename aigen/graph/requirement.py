"""One requirement definition for a root node, on correct and on faulty circuits (E071).

For a root node (a gate of an AIG, or a cell / the output pointer of a grid state), simulate the circuit with
the root forced to 0 and to 1. Against the *target* table T, every row is

* **required 0**  only root = 0 gives the target's value there;
* **required 1**  only root = 1 does;
* **either**      both do (the row does not care about the root);
* **neither**     neither does (no function at this root can make the row right).

The local cost of a candidate root function b is the number of rows the output gets wrong with the root set to
b: ``cost(b) = |b & req0| + |~b & req1| + |neither|``. Rows are bits of Python ints (row r = bit r), so any
number of inputs works.

On a *correct* circuit (it computes T) every row is required-(current value) or either, so the classes reduce to
the patch bank's hole requirement (care = rows where flipping the root flips the output, req = the root's value
there). On a faulty circuit they differ: the parent-derived requirement asks the root to keep its current value,
while the target may need the complement (docs/patch_construction/review_E061_E064_2026-11-11.md). The repair
loop's observability target (``debug_loop.Target``) is the required-0/1 rows: care = req0 | req1, req = req1.

Forcing one simulation per value is not needed: with the current output ``out`` and the output with the root
complemented ``flip``, the output with the root forced to v is ``out`` where the root already equals v and
``flip`` elsewhere (``from_flip``).

Also here: the joint relation of several roots (``joint_pass``: rows that pass for every assignment, which is
not the product of independent masks), and the aggregation of rows by boundary pattern (``boundary_classes``:
rows a window cannot tell apart must take one value, so conflicting rows cost at least the minority).
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Dict, List, Sequence, Tuple

from ..aig import AIG, full_mask


def pc(v: int) -> int:
    return int(v).bit_count()


@dataclass(frozen=True)
class Requirement:
    req0: int
    req1: int
    either: int
    neither: int
    mask: int

    @property
    def care(self) -> int:
        """Rows that need one particular value (the observability rows of a correct or faulty circuit)."""
        return self.req0 | self.req1

    @property
    def req(self) -> int:
        """The value they need, on care rows (0 elsewhere)."""
        return self.req1

    def cost(self, b: int) -> int:
        """Wrong output rows with the root's function set to b."""
        return pc(b & self.req0) + pc(~b & self.req1 & self.mask) + pc(self.neither)

    def best_cost(self) -> int:
        """The floor: only neither rows stay wrong."""
        return pc(self.neither)

    def counts(self) -> Dict[str, int]:
        return {"req0": pc(self.req0), "req1": pc(self.req1), "either": pc(self.either), "neither": pc(self.neither)}


def classify(y0: int, y1: int, tt: int, mask: int) -> Requirement:
    """Rows from the outputs with the root forced to 0 (``y0``) and to 1 (``y1``)."""
    ok0 = ~(y0 ^ tt) & mask
    ok1 = ~(y1 ^ tt) & mask
    return Requirement(ok0 & ~ok1 & mask, ok1 & ~ok0 & mask, ok0 & ok1, mask & ~(ok0 | ok1), mask)


def from_flip(root: int, out: int, flip: int, tt: int, mask: int) -> Requirement:
    """The same from one extra simulation: ``root`` the root's table, ``out`` the output as is, ``flip`` the
    output with the root complemented on every row."""
    y1 = (out & root) | (flip & ~root & mask)
    y0 = (out & ~root & mask) | (flip & root)
    return classify(y0, y1, tt, mask)


def forced_vars(aig: AIG, force: Dict[int, int]) -> List[int]:
    """Truth table of every variable with the variables in ``force`` (var -> table) held at the given tables."""
    mask = full_mask(aig.n)
    vals = aig.simulate_vars()
    base = aig.n + 1
    for v, t in force.items():
        if v < base:
            raise ValueError("only gate variables can be forced")
    first = min(force) - base if force else aig.num_gates
    for v, t in force.items():
        vals[v] = t & mask
    for k in range(first, aig.num_gates):
        v = base + k
        if v in force:
            continue
        a, b = aig.gates[k]
        vals[v] = (vals[a >> 1] ^ (mask if a & 1 else 0)) & (vals[b >> 1] ^ (mask if b & 1 else 0))
    return vals


def output_of(aig: AIG, vals: List[int]) -> int:
    o = aig.outputs[0]
    return vals[o >> 1] ^ (full_mask(aig.n) if o & 1 else 0)


def aig_requirement(aig: AIG, tt: int, root_var: int) -> Requirement:
    """Requirement of a gate variable of a single-output AIG against target ``tt``."""
    if aig.m != 1:
        raise ValueError("single-output circuits only")
    mask = full_mask(aig.n)
    y0 = output_of(aig, forced_vars(aig, {root_var: 0}))
    y1 = output_of(aig, forced_vars(aig, {root_var: mask}))
    return classify(y0, y1, int(tt), mask)


def joint_pass(aig: AIG, tt: int, roots: Sequence[int]) -> Dict[Tuple[int, ...], int]:
    """For every 0/1 assignment of the roots (each forced on every row), the rows where the output is right.
    A row's allowed assignments are the keys whose mask has the row: a relation between the roots, which is
    in general not the product of each root's own requirement."""
    mask = full_mask(aig.n)
    out = {}
    for a in product((0, 1), repeat=len(roots)):
        vals = forced_vars(aig, {r: (mask if v else 0) for r, v in zip(roots, a)})
        out[a] = ~(output_of(aig, vals) ^ int(tt)) & mask
    return out


def boundary_classes(req: Requirement, boundary: Sequence[int], n: int) -> dict:
    """Rows grouped by the values of the boundary signals (the only signals a window over them can read):
    each pattern's counts of required-0 / required-1 / either / neither rows, the patterns that need both
    values (no function of these signals is exact), and the least cost any such function can reach."""
    groups: Dict[Tuple[int, ...], List[int]] = {}
    for r in range(1 << n):
        key = tuple((int(s) >> r) & 1 for s in boundary)
        bit = 1 << r
        cls = 0 if req.req0 & bit else 1 if req.req1 & bit else 2 if req.either & bit else 3
        g = groups.setdefault(key, [0, 0, 0, 0])
        g[cls] += 1
    conflicts = [k for k, g in groups.items() if g[0] and g[1]]
    least = sum(min(g[1], g[0]) + g[3] for g in groups.values())
    return {"patterns": groups, "conflicts": conflicts, "least_cost": least, "exact_possible": not conflicts}
