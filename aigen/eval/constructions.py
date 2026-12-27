"""Classical constructions and analyses that use no network (docs/abc_methods_review.md §1).

Everything works on truth tables as Python ints (bit r = row r, PI i = (r >> i) & 1) and returns real
``AIG`` objects, which the caller can check by exact simulation:

* ``shannon_aig``      the full split (Shannon expansion) in one input order, gates reused by function;
* ``fixed_orders`` / ``best_shannon``  the fixed list of orders and the fewest-gates choice among them;
* ``split_tree``       the truncated split, with the best constant or input at each leaf;
* ``corrected``        guaranteed correction: output XOR a circuit for the wrong rows;
* ``walsh_by_degree``  how much of the agreement with a target sits at each Walsh degree;
* ``gate_census``      products of literals, duplicates and trivial gates among a circuit's gates.
"""
from __future__ import annotations

import itertools
import random
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..aig import AIG, full_mask, pi_tables


class Builder:
    """Builds an AIG over tables: every signal is (literal, table), and a gate with a table that already
    exists, in either polarity, is reused. Results that need no gate at all use none."""

    def __init__(self, n: int):
        self.n, self.mask = n, full_mask(n)
        self.aig = AIG(n)
        self.known: Dict[int, int] = {0: 0, self.mask: 1}          # table -> literal
        for i, p in enumerate(pi_tables(n)):
            self.known[p] = 2 * (i + 1)
            self.known[p ^ self.mask] = 2 * (i + 1) + 1

    def const(self, value: bool) -> Tuple[int, int]:
        return (1, self.mask) if value else (0, 0)

    def pi(self, i: int) -> Tuple[int, int]:
        return 2 * (i + 1), pi_tables(self.n)[i]

    def inv(self, a: Tuple[int, int]) -> Tuple[int, int]:
        return a[0] ^ 1, a[1] ^ self.mask

    def and_(self, a: Tuple[int, int], b: Tuple[int, int]) -> Tuple[int, int]:
        t = a[1] & b[1]
        if t in self.known:
            return self.known[t], t
        lit = self.aig.add_and(a[0], b[0])
        self.known[t], self.known[t ^ self.mask] = lit, lit ^ 1
        return lit, t

    def or_(self, a, b):
        return self.inv(self.and_(self.inv(a), self.inv(b)))

    def mux(self, s, hi, lo):
        return self.or_(self.and_(s, hi), self.and_(self.inv(s), lo))

    def xor(self, a, b):
        return self.or_(self.and_(a, self.inv(b)), self.and_(self.inv(a), b))


def cofactors(t: int, i: int, n: int) -> Tuple[int, int]:
    """(t with PI i fixed to 1, t with PI i fixed to 0), each as a table over all rows."""
    p, sh = pi_tables(n)[i], 1 << i
    hi, lo = t & p, t & (full_mask(n) ^ p)
    return hi | (hi >> sh), lo | (lo << sh)


def shannon_aig(t: int, n: int, order: Sequence[int]) -> AIG:
    """The full split of table ``t``, splitting on the inputs in ``order``. Always exact; only live gates."""
    b = Builder(n)

    def rec(f: int, i: int):
        if f in b.known:
            return b.known[f], f
        hi, lo = cofactors(f, order[i], n)
        if hi == lo:
            return rec(hi, i + 1)
        h, l = rec(hi, i + 1), rec(lo, i + 1)
        return b.mux(b.pi(order[i]), h, l)

    out = rec(t, 0)
    b.aig.outputs = [out[0]]
    return b.aig.prune()


def fixed_orders(n: int, count: int = 60, seed: int = 0) -> List[Tuple[int, ...]]:
    """One fixed list of input orders. With count >= n! it is every order. The first input is balanced
    across the list, so each input opens the same number of orders."""
    every = list(itertools.permutations(range(n)))
    if count >= len(every):
        return every
    rng = random.Random(seed)
    groups = [[o for o in every if o[0] == i] for i in range(n)]
    for g in groups:
        rng.shuffle(g)
    return [groups[k % n][k // n] for k in range(count)]


def best_shannon(t: int, n: int, orders: Sequence[Sequence[int]]) -> Tuple[AIG, int, List[int]]:
    """The recipe: fewest gates, then least depth, then first in the list. Returns (circuit, index of the
    order, per first-input the fewest gates of any order opening with it)."""
    best, best_key, which = None, None, -1
    by_first = [1 << 30] * n
    for k, o in enumerate(orders):
        a = shannon_aig(t, n, o)
        key = (a.num_gates, a.depth())
        by_first[o[0]] = min(by_first[o[0]], a.num_gates)
        if best_key is None or key < best_key:
            best, best_key, which = a, key, k
    return best, which, by_first


def _leaf_choice(t: int, rows: int, n: int) -> Tuple[int, Optional[int], bool]:
    """Fewest wrong rows on ``rows`` over constants and inputs: (wrong, input or None, negated)."""
    k = bin(rows).count("1")
    ones = bin(t & rows).count("1")
    best = (ones, None, False) if ones <= k - ones else (k - ones, None, True)
    for i, p in enumerate(pi_tables(n)):
        w = bin((t ^ p) & rows).count("1")
        if w < best[0]:
            best = (w, i, False)
        if k - w < best[0]:
            best = (k - w, i, True)
    return best


def split_tree(t: int, n: int, depth: int) -> AIG:
    """Split on ``depth`` inputs, choosing the set of inputs with the fewest wrong rows, with the best
    constant or input at each leaf. The tree is written as multiplexers with gates reused by function."""
    mask = full_mask(n)
    pis = pi_tables(n)
    best_w, best_vs, best_leaves = None, None, None
    for vs in itertools.combinations(range(n), depth):
        total, leaves = 0, {}
        for bits in itertools.product((0, 1), repeat=depth):
            rows = mask
            for v, bit in zip(vs, bits):
                rows &= pis[v] if bit else mask ^ pis[v]
            w, i, neg = _leaf_choice(t, rows, n)
            total += w
            leaves[bits] = (i, neg)
        if best_w is None or total < best_w:
            best_w, best_vs, best_leaves = total, vs, leaves
    b = Builder(n)

    def rec(level: int, bits: tuple):
        if level == depth:
            i, neg = best_leaves[bits]
            s = b.const(False) if i is None else b.pi(i)
            return b.inv(s) if neg else s
        return b.mux(b.pi(best_vs[level]), rec(level + 1, bits + (1,)), rec(level + 1, bits + (0,)))

    b.aig.outputs = [rec(0, ())[0]]
    return b.aig.prune()


def corrected(sample: AIG, target: int, orders: Sequence[Sequence[int]]) -> Tuple[AIG, int]:
    """(sample's output XOR a circuit for its wrong rows, gates in that patch). The patch is the fewest-gates
    full split of the wrong rows. An exact sample comes back as it is, with no patch."""
    n = sample.n
    now = sample.simulate()[0]
    wrong = now ^ target
    if wrong == 0:
        return sample.copy(), 0
    patch, _, _ = best_shannon(wrong, n, orders)
    out = sample.copy()
    base = sample.num_vars                                       # the patch's first gate variable

    def move(lit: int) -> int:
        v = lit >> 1
        return lit if v <= n else 2 * (v - n - 1 + base) + (lit & 1)

    for a, b in patch.gates:
        out.gates.append((move(a), move(b)))
    p, s = move(patch.outputs[0]), sample.outputs[0]
    u = out.add_and(s, p ^ 1)
    v = out.add_and(s ^ 1, p)
    w = out.add_and(u ^ 1, v ^ 1)
    out.outputs = [w ^ 1]
    return out, patch.num_gates


# ------------------------------------------------------------------ Walsh spectrum
def walsh(signs: np.ndarray) -> np.ndarray:
    """Walsh-Hadamard transform over the last axis (length 2^n) of +1/-1 values, divided by 2^n."""
    a = np.asarray(signs, dtype=np.float64).copy()
    R = a.shape[-1]
    h = 1
    while h < R:
        for i in range(0, R, 2 * h):
            u = a[..., i:i + h].copy()
            v = a[..., i + h:i + 2 * h].copy()
            a[..., i:i + h] = u + v
            a[..., i + h:i + 2 * h] = u - v
        h *= 2
    return a / R


def walsh_by_degree(output: np.ndarray, target: np.ndarray, n: int) -> np.ndarray:
    """(..., n+1): the part of the correlation between ``output`` and ``target`` (bool, (..., R)) at each
    Walsh degree. The parts add up to the correlation itself, 1 - 2 * wrong rows / R."""
    R = 1 << n
    fo = walsh(1.0 - 2.0 * np.asarray(output, dtype=np.float64))
    ft = walsh(1.0 - 2.0 * np.asarray(target, dtype=np.float64))
    deg = np.array([bin(s).count("1") for s in range(R)])
    prod = fo * ft
    return np.stack([prod[..., deg == d].sum(-1) for d in range(n + 1)], -1)


# ------------------------------------------------------------------ gate census
def cube_tables(n: int) -> Dict[int, int]:
    """Every product of literals of 1 to n inputs: table -> number of literals."""
    mask = full_mask(n)
    pis = pi_tables(n)
    out: Dict[int, int] = {}
    for k in range(1, n + 1):
        for vs in itertools.combinations(range(n), k):
            for pol in itertools.product((0, 1), repeat=k):
                t = mask
                for v, p in zip(vs, pol):
                    t &= pis[v] if p else mask ^ pis[v]
                out[t] = k
    return out


def gate_census(aig: AIG, cubes: Optional[Dict[int, int]] = None) -> Dict[str, float]:
    """Shares of a circuit's gates, in either polarity: products of literals (of two or more), duplicates
    of an earlier gate's function, and gates whose function is a constant or an input."""
    n = aig.n
    cubes = cube_tables(n) if cubes is None else cubes
    mask = full_mask(n)
    vals = aig.simulate_vars()
    trivial = {0, mask}
    for p in pi_tables(n):
        trivial |= {p, p ^ mask}
    G = aig.num_gates
    seen, cube, dup, triv = set(), 0, 0, 0
    for t in vals[n + 1:]:
        key = min(t, t ^ mask)
        if t in trivial:
            triv += 1
        elif t in cubes or (t ^ mask) in cubes:
            cube += 1
        if key in seen:
            dup += 1
        seen.add(key)
    d = max(G, 1)
    return {"gates": float(G), "product_share": cube / d, "duplicate_share": dup / d, "trivial_share": triv / d}
