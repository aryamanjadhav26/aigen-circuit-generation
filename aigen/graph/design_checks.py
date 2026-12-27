"""Pure helpers for the design note's decisive checks (docs/DESIGN_NOTE.md §7). No model code here.

* Solution mixing (E096): do a draft's correct gates come from one valid circuit or from several?
  Gate functions are compared modulo complement; functions of at most ``TRIVIAL_SUPPORT`` inputs are shared by
  almost every circuit and are left out.
* Partial commitment (E095): which reference gates are frozen, and for each free gate whether the gates below it
  are known (bottom-up determined) or only a gate that reads it (top-down determined).

Truth tables are Python ints, bit r = row r, PI i = (r >> i) & 1 (the repo convention).
"""
from __future__ import annotations

from functools import lru_cache
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from aigen.aig import AIG, full_mask, transform_npn

TRIVIAL_SUPPORT = 2


# ------------------------------------------------------------------------------------------ functions
def canon(v: int, n: int) -> int:
    """A function modulo complement."""
    return min(v, v ^ full_mask(n))


@lru_cache(maxsize=1 << 18)
def support(v: int, n: int) -> int:
    """Number of inputs the function depends on."""
    R = 1 << n
    s = 0
    for i in range(n):
        step = 1 << i
        for r in range(R):
            if not (r >> i) & 1 and ((v >> r) & 1) != ((v >> (r | step)) & 1):
                s += 1
                break
    return s


def nontrivial(v: int, n: int) -> bool:
    return support(v, n) > TRIVIAL_SUPPORT


def column_keys(cols: np.ndarray, n: int) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized: (S, R) bool node tables -> (canonical functions as uint64 (S,), non-trivial mask (S,)). R <= 64."""
    cols = np.asarray(cols, dtype=bool)
    R = 1 << n
    if R > 64:
        raise ValueError("column_keys handles at most six inputs")
    rows = np.arange(R)
    dep = np.zeros((cols.shape[0], n), dtype=bool)
    for i in range(n):
        dep[:, i] = (cols != cols[:, rows ^ (1 << i)]).any(1)
    w = np.zeros(cols.shape[0], dtype=np.uint64)
    for r in range(R):
        w |= cols[:, r].astype(np.uint64) << np.uint64(r)
    mask = np.uint64((1 << R) - 1)
    return np.minimum(w, w ^ mask), dep.sum(1) > TRIVIAL_SUPPORT


def bits_to_int(bits: np.ndarray) -> int:
    """(R,) bool row vector -> int, bit r = row r."""
    return int.from_bytes(np.packbits(np.asarray(bits, dtype=np.uint8), bitorder="little").tobytes(), "little")


def aig_gate_functions(aig: AIG) -> Set[int]:
    """Canonical functions of the live, non-trivial gates of a circuit."""
    vals = aig.simulate_vars()
    base = aig.n + 1
    return {canon(vals[base + k], aig.n) for k in aig.live_gates() if nontrivial(vals[base + k], aig.n)}


# ----------------------------------------------------------------------------------- NPN alternatives
def npn_view(tt: int, n: int, perm: Sequence[int], in_neg: int) -> int:
    """The same function in other coordinates: h(y) = f(x) with y[perm[i]] = x[i] ^ neg_i, so that
    ``transform_npn(circuit_of_h, perm, in_neg, [0])`` computes f again."""
    R = 1 << n
    h = 0
    for y in range(R):
        x = 0
        for i in range(n):
            x |= (((y >> perm[i]) & 1) ^ ((in_neg >> i) & 1)) << i
        h |= ((tt >> x) & 1) << y
    return h


def back_to_f(aig_h: AIG, perm: Sequence[int], in_neg: int) -> AIG:
    return transform_npn(aig_h, perm, in_neg, [0])


# --------------------------------------------------------------------------------------- mixing stats
def mixing_stats(draft: Sequence[Tuple[int, Tuple[Optional[int], ...]]], circuits: Sequence[Set[int]]) -> Dict[str, float]:
    """How a draft's matched gates are spread over a set of valid circuits.

    ``draft``: one entry per live non-trivial gate: (canonical function, canonical functions of its non-trivial
    fan-ins; None for a fan-in that is a PI, a constant or trivial). ``circuits``: canonical non-trivial gate
    functions of each valid circuit.

    Returns per-draft shares of its non-trivial gates: ``any`` (matched in some circuit), ``best`` (matched in the
    single best circuit), ``mixing`` = 1 - best / any (0: every match comes from one circuit; NaN with no match),
    ``sources`` (circuits a greedy cover needs for every matched gate), ``coherent`` (largest share of gates that
    are matched in one circuit together with every non-trivial fan-in, i.e. pieces of that circuit's structure).
    """
    G = len(draft)
    nan = float("nan")
    if G == 0 or not circuits:
        return {"gates": float(G), "any": nan, "best": nan, "mixing": nan, "sources": nan, "coherent": nan}
    union = set().union(*circuits)
    matched = [i for i, (f, _) in enumerate(draft) if f in union]
    per = [{i for i in matched if draft[i][0] in c} for c in circuits]
    best = max(len(p) for p in per)
    coherent = 0
    for c in circuits:
        k = sum(1 for f, ins in draft if f in c and all(a is None or a in c for a in ins))
        coherent = max(coherent, k)
    left, sources = set(matched), 0
    while left:
        j = max(range(len(per)), key=lambda q: len(per[q] & left))
        left -= per[j]
        sources += 1
    return {"gates": float(G), "any": len(matched) / G, "best": best / G,
            "mixing": (1.0 - best / len(matched)) if matched else nan, "sources": float(sources), "coherent": coherent / G}


def grid_draft_gates(cols: np.ndarray, x: np.ndarray, live: np.ndarray, n: int, W: int, L: int,
                     null: int) -> List[Tuple[int, Tuple[Optional[int], ...]]]:
    """Draft entries for ``mixing_stats`` from one simulated grid state.

    ``cols`` (S, R) bool node tables (node 0 constant, 1..n PIs, 1+n+cell cells); ``x`` (V,) wires; ``live`` (L*W,)
    cells in the output cone."""
    kv, nt = column_keys(cols, n)

    def key(node: int) -> Optional[int]:
        if node <= n or not nt[node]:
            return None
        return int(kv[node])

    out = []
    for c in np.flatnonzero(live):
        a, b = int(x[2 * c]), int(x[2 * c + 1])
        if a == null or b == null:
            continue
        f = key(1 + n + int(c))
        if f is None:
            continue
        out.append((f, (key(a >> 1), key(b >> 1))))
    return out


# --------------------------------------------------------------------------------- partial commitment
CLASSES = ("inputs_known", "reader_known", "neither")


def commit_cells(cells: Iterable[int], frac: float, rng: np.random.Generator) -> Tuple[Set[int], bool]:
    """A random share ``frac`` of the reference's cells to freeze (rounded), and whether the output is frozen
    (with probability ``frac``)."""
    cells = sorted(cells)
    k = int(round(frac * len(cells)))
    pick = set(int(c) for c in rng.choice(cells, size=k, replace=False)) if k else set()
    return pick, bool(rng.random() < frac)


def free_gate_classes(x1: np.ndarray, cells: Iterable[int], frozen: Set[int], out_frozen: bool, n: int,
                      L: int, W: int) -> Dict[int, str]:
    """For every free reference cell: ``inputs_known`` when every fan-in is a PI, a constant or a frozen cell
    (the gate is determined from below); else ``reader_known`` when a frozen cell (or the frozen output) reads it
    (only a requirement from above could determine it); else ``neither``."""
    cells = set(int(c) for c in cells)
    LW = L * W
    readers: Dict[int, Set[int]] = {c: set() for c in cells}
    fanin: Dict[int, List[int]] = {}
    for c in cells:
        ins = []
        for v in (2 * c, 2 * c + 1):
            node = int(x1[v]) >> 1
            if node > n and node - 1 - n in cells:
                ins.append(node - 1 - n)
                readers[node - 1 - n].add(c)
        fanin[c] = ins
    out_reads = {int(x1[2 * LW + j]) >> 1 for j in range(len(x1) - 2 * LW)}
    res = {}
    for c in cells - frozen:
        if all(i in frozen for i in fanin[c]):
            res[c] = "inputs_known"
        elif (readers[c] & frozen) or (out_frozen and (1 + n + c) in out_reads):
            res[c] = "reader_known"
        else:
            res[c] = "neither"
    return res
