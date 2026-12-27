"""Truth-table utilities: packing, NPN transforms, canonical forms.

Truth tables are Python ints (bit r = value on row r, PI i = (r >> i) & 1), or numpy
arrays of 0/1 with shape (..., 2**n) when vectorised. See aigen/aig.py for the contract.
"""
from __future__ import annotations

import itertools
from typing import List, Sequence, Tuple

import numpy as np

from .aig import full_mask


def tt_to_bits(tt: int, n: int) -> np.ndarray:
    R = 1 << n
    return np.array([(tt >> r) & 1 for r in range(R)], dtype=np.uint8)


def bits_to_tt(bits: Sequence[int]) -> int:
    t = 0
    for r, b in enumerate(bits):
        if b:
            t |= 1 << r
    return t


def tt_to_hex(tt: int, n: int) -> str:
    """Hex string MSB-first, as accepted by ABC ``read_truth``."""
    digits = max(1, (1 << n) // 4)
    return format(tt, f"0{digits}x")


def hex_to_tt(s: str) -> int:
    return int(s, 16)


def npn_row_map(n: int, perm: Sequence[int], in_neg: int) -> np.ndarray:
    """rowmap[r] = row of the ORIGINAL function evaluated for new row r.

    New PI i feeds old PI perm[i], complemented if bit i of in_neg is set, so the
    old input vector y satisfies y[perm[i]] = x[i] ^ neg_i.
    """
    R = 1 << n
    out = np.zeros(R, dtype=np.int64)
    for r in range(R):
        y = 0
        for i in range(n):
            bit = ((r >> i) & 1) ^ ((in_neg >> i) & 1)
            y |= bit << perm[i]
        out[r] = y
    return out


def npn_transform(tt: int, n: int, perm: Sequence[int], in_neg: int, out_neg: int) -> int:
    """Truth table of g(x) = f(y) ^ out_neg with y[perm[i]] = x[i] ^ in_neg_i.

    Matches ``aig.transform_npn`` for single-output functions.
    """
    rm = npn_row_map(n, perm, in_neg)
    g = 0
    for r in range(1 << n):
        if (tt >> int(rm[r])) & 1:
            g |= 1 << r
    return g ^ (full_mask(n) if out_neg else 0)


def all_npn_transforms(n: int) -> List[Tuple[Tuple[int, ...], int, int]]:
    return [(p, s, o) for p in itertools.permutations(range(n))
            for s in range(1 << n) for o in (0, 1)]


def npn_canonical_all(n: int) -> np.ndarray:
    """Canonical representative (minimum integer) of the NPN class of every
    single-output n-input function. Vectorised; intended for n <= 4.
    """
    R = 1 << n
    F = 1 << R
    funcs = np.arange(F, dtype=np.int64)
    bits = ((funcs[:, None] >> np.arange(R)[None, :]) & 1).astype(np.int64)
    weights = (1 << np.arange(R)).astype(np.int64)
    best = funcs.copy()
    full = F - 1
    for p in itertools.permutations(range(n)):
        for s in range(1 << n):
            rm = npn_row_map(n, p, s)
            g = bits[:, rm] @ weights
            np.minimum(best, g, out=best)
            np.minimum(best, g ^ full, out=best)
    return best
