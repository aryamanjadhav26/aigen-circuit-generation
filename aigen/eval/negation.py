"""Negation search: flip any set of inputs and the output of a finished circuit, keep the best.

Flipping polarities adds no gates and changes no depth in an AIG. A circuit g becomes
``g(x ^ s) ^ o``, so all 2^(n+1) variants can be scored from g's table alone. Choosing among them
looks at the target, so searched numbers are always reported apart from raw ones, next to a
control that gets the same search.
"""
from __future__ import annotations

import numpy as np


def searched_wrong(bits: np.ndarray, tt: np.ndarray):
    """``bits`` (..., R) and ``tt`` (..., R) bool for one output. Returns (fewest wrong rows over all
    variants (...), input mask s, output flip o) of the best variant."""
    R = bits.shape[-1]
    rows = np.arange(R)
    best, best_s, best_o = None, None, None
    for s in range(R):
        wrong = (bits[..., rows ^ s] ^ tt).sum(-1)
        flip = R - wrong < wrong
        cur = np.where(flip, R - wrong, wrong)
        if best is None:
            best, best_s, best_o = cur.copy(), np.zeros_like(cur), flip.copy()
        else:
            take = cur < best
            best = np.where(take, cur, best)
            best_s = np.where(take, s, best_s)
            best_o = np.where(take, flip, best_o)
    return best, best_s, best_o
