"""NPN canonical form of truth tables with up to 6 inputs, with the transform that reaches it.

The canonical form is the smallest table (as an integer, bit r = row r) over every input
permutation, input negation and output negation. The transforms are those of
``aigen.model.train_data.npn_rowmap`` / ``apply_npn``, so the circuit can follow its table:
the transform keeps gate count and depth, and undoing it after generation is free.

Cost at 6 inputs is 92,160 candidates per table, about 15-30 ms per table on one core.
"""
from __future__ import annotations

import itertools
from typing import Tuple

import numpy as np

from ..model.train_data import npn_rowmap


def all_rowmaps(n: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(maps (K, R), perms (K, n), negs (K,)) for every input permutation and negation."""
    perms = np.array(list(itertools.permutations(range(n))), dtype=np.int64)
    maps, ps, ss = [], [], []
    for p in perms:
        for s in range(1 << n):
            maps.append(npn_rowmap(n, p, s))
            ps.append(p)
            ss.append(s)
    return np.stack(maps), np.stack(ps), np.array(ss, dtype=np.int64)


def canonicalize(bits: np.ndarray, maps: np.ndarray, batch: int = 2048):
    """``bits`` (T, R) bool. Returns (canon (T,) uint64, best transform index (T,), output negated (T,))."""
    T, R = bits.shape
    if R > 64:
        raise ValueError("canonicalize handles at most 6 inputs")
    weight = np.uint64(1) << np.arange(R, dtype=np.uint64)
    full = np.uint64((1 << R) - 1) if R < 64 else np.iinfo(np.uint64).max
    best = np.full(T, np.iinfo(np.uint64).max, dtype=np.uint64)
    which = np.zeros(T, dtype=np.int64)
    neg = np.zeros(T, dtype=bool)
    for start in range(0, len(maps), batch):
        m = maps[start:start + batch]
        v = (bits[:, m].astype(np.uint64) * weight).sum(-1, dtype=np.uint64)   # (T, k)
        c = v ^ full
        low = np.minimum(v, c)
        j = low.argmin(1)
        val = low[np.arange(T), j]
        better = val < best
        best[better] = val[better]
        which[better] = start + j[better]
        neg[better] = (c[np.arange(T), j] < v[np.arange(T), j])[better]
    return best, which, neg
