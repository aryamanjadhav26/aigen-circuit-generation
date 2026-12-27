"""On-disk format shared by all datasets.

A *reference file* (``.npz``) holds S functions with one reference AIG each:

=============  ==================  ===============================================
key            shape / dtype       meaning
=============  ==================  ===============================================
``n``          ()   int            number of inputs (same for all rows)
``m``          ()   int            number of outputs
``tt``         (S, m, ceil(R/8))   packed truth tables, ``np.packbits(bitorder="little")``
``gates``      (S, Gmax, 2) int32  AIGER fan-in literals, padded with -1
``outs``       (S, m) int32        AIGER output literals
``num_gates``  (S,) int32          number of real gates (all live after pruning)
``depth``      (S,) int32          reference depth (ANDs on longest path)
``func_id``    (S,) int64          stable id of the function within its collection
=============  ==================  ===============================================

Only ``gates[i, :num_gates[i]]`` is real.
"""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np

from ..aig import AIG


def pack_tt(tts: Sequence[Sequence[int]], n: int) -> np.ndarray:
    """List (S) of lists (m) of int truth tables -> packed uint8 (S, m, ceil(R/8))."""
    R = 1 << n
    S, m = len(tts), len(tts[0])
    bits = np.zeros((S, m, R), dtype=np.uint8)
    rows = np.arange(R)
    for i, t in enumerate(tts):
        for j, x in enumerate(t):
            # Python ints -> bits, vectorised through bytes
            b = np.frombuffer(int(x).to_bytes((R + 7) // 8, "little"), dtype=np.uint8)
            bits[i, j] = np.unpackbits(b, bitorder="little")[:R]
    del rows
    return np.packbits(bits, axis=-1, bitorder="little")


def unpack_tt(packed: np.ndarray, n: int) -> np.ndarray:
    """Packed (..., ceil(R/8)) -> 0/1 uint8 (..., R)."""
    R = 1 << n
    return np.unpackbits(packed, axis=-1, bitorder="little")[..., :R]


def bits_to_int(bits: np.ndarray) -> int:
    return int.from_bytes(np.packbits(bits.astype(np.uint8), bitorder="little").tobytes(), "little")


def aigs_to_arrays(aigs: Sequence[AIG]) -> Dict[str, np.ndarray]:
    S = len(aigs)
    gmax = max(1, max(a.num_gates for a in aigs))
    m = aigs[0].m
    gates = np.full((S, gmax, 2), -1, dtype=np.int32)
    outs = np.zeros((S, m), dtype=np.int32)
    ng = np.zeros(S, dtype=np.int32)
    dep = np.zeros(S, dtype=np.int32)
    for i, a in enumerate(aigs):
        if a.num_gates:
            gates[i, :a.num_gates] = np.asarray(a.gates, dtype=np.int32)
        outs[i] = a.outputs
        ng[i] = a.num_gates
        dep[i] = a.depth()
    return {"gates": gates, "outs": outs, "num_gates": ng, "depth": dep}


def save_refs(path: str, n: int, tts: Sequence[Sequence[int]], aigs: Sequence[AIG],
              func_id: Sequence[int], **extra) -> None:
    arr = aigs_to_arrays(aigs)
    np.savez_compressed(path, n=np.int64(n), m=np.int64(len(tts[0])), tt=pack_tt(tts, n),
                        func_id=np.asarray(func_id, dtype=np.int64), **arr, **extra)


def load_refs(path: str) -> Dict[str, np.ndarray]:
    with np.load(path) as z:
        d = {k: z[k] for k in z.files}
    d["n"] = int(d["n"])
    d["m"] = int(d["m"])
    d["tt_bits"] = unpack_tt(d["tt"], d["n"])
    return d


def row_aig(d: Dict[str, np.ndarray], i: int) -> AIG:
    g = int(d["num_gates"][i])
    gates = [tuple(int(x) for x in row) for row in d["gates"][i, :g]]
    return AIG(d["n"], gates, [int(x) for x in d["outs"][i]])


def row_tts(d: Dict[str, np.ndarray], i: int) -> List[int]:
    return [bits_to_int(b) for b in d["tt_bits"][i]]


def subset(d: Dict[str, np.ndarray], idx: np.ndarray) -> Dict[str, np.ndarray]:
    out = {}
    for k, v in d.items():
        if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == len(d["func_id"]):
            out[k] = v[idx]
        else:
            out[k] = v
    return out
