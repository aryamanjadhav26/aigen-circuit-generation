"""Layered-grid encoding of AIGs (the discrete state space of the generative model).

A *grid* has ``L`` layers of ``W`` gate cells each. Model node indices are::

    0                 constant FALSE
    1 .. n            primary inputs                       (layer 0)
    1+n + (l-1)*W + w gate cell w of layer l, l = 1..L     (layer l)
    1+n + L*W + j     output j                             (layer L+1, sinks)

A *candidate* (the value of a pointer variable) is ``2*node + polarity`` for a
non-output node, or ``NULL = 2*(1+n+L*W)``, which marks an unused gate cell.

Variables: each gate cell has two fan-in slots, each output has one pointer.
Gate cells in layer l may only point at nodes in layers < l (any earlier layer,
either polarity, never the constant), so **circuit depth <= L by construction**.
Outputs may point at any non-output node including the constant.

A cell is *used* iff neither slot is NULL. Decoding treats a NULL cell as constant
FALSE if something points at it and then prunes dead logic, so every assignment of
allowed values decodes to a valid AIG. The per-example *depth budget* ``Lb <= L``
fixes every cell in layers > Lb to NULL (not a variable).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from .aig import AIG


@dataclass(frozen=True)
class Grid:
    n: int
    m: int
    L: int
    W: int

    @property
    def num_nodes(self) -> int:          # including outputs
        return 1 + self.n + self.L * self.W + self.m

    @property
    def num_src(self) -> int:            # nodes that can be pointed at
        return 1 + self.n + self.L * self.W

    @property
    def null(self) -> int:
        return 2 * self.num_src

    @property
    def num_cand(self) -> int:           # candidate vocabulary incl. NULL
        return 2 * self.num_src + 1

    @property
    def num_vars(self) -> int:
        return 2 * self.L * self.W + self.m

    def cell_node(self, l: int, w: int) -> int:
        return 1 + self.n + (l - 1) * self.W + w

    def out_node(self, j: int) -> int:
        return 1 + self.n + self.L * self.W + j

    def node_layer(self) -> np.ndarray:
        lay = np.zeros(self.num_nodes, dtype=np.int64)
        for l in range(1, self.L + 1):
            lay[1 + self.n + (l - 1) * self.W: 1 + self.n + l * self.W] = l
        lay[self.num_src:] = self.L + 1
        return lay

    def node_type(self) -> np.ndarray:
        """0 const, 1 PI, 2 gate cell, 3 output."""
        t = np.full(self.num_nodes, 2, dtype=np.int64)
        t[0] = 0
        t[1:1 + self.n] = 1
        t[self.num_src:] = 3
        return t

    # variable v -> (node, slot). Gate vars first (cell-major, slot-minor), then outputs.
    def var_node(self) -> np.ndarray:
        g = np.repeat(np.arange(1 + self.n, self.num_src), 2)
        return np.concatenate([g, np.arange(self.num_src, self.num_nodes)])

    def var_slot(self) -> np.ndarray:
        return np.concatenate([np.tile([0, 1], self.L * self.W), np.full(self.m, 2)])

    def var_layer(self) -> np.ndarray:
        return self.node_layer()[self.var_node()]

    def allowed(self) -> np.ndarray:
        """(num_vars, num_cand) bool: static legality (ignores the per-example budget)."""
        lay = self.node_layer()[: self.num_src]
        cand_layer = np.repeat(lay, 2)
        A = np.zeros((self.num_vars, self.num_cand), dtype=bool)
        vl = self.var_layer()
        for v in range(self.num_vars):
            l = vl[v]
            if l <= self.L:                               # gate slot
                A[v, :2 * self.num_src] = cand_layer < l
                A[v, 0:2] = False                         # no constant fan-ins
                A[v, self.null] = True
            else:                                         # output pointer
                A[v, :2 * self.num_src] = True
        return A


def levelize(aig: AIG) -> List[int]:
    """ASAP level (1-based) of every gate; 0 never occurs for gates."""
    lev = aig.levels()
    return [lev[aig.gate_var(k)] for k in range(aig.num_gates)]


def encode(aig: AIG, grid: Grid, rng: Optional[np.random.Generator] = None,
           shuffle: bool = True, swap: bool = True, placement: str = "asap",
           budget: Optional[int] = None) -> Optional[np.ndarray]:
    """Reference AIG -> clean state x1 of shape (num_vars,), or None if it does not fit.

    ``placement``: ``asap`` (layer = level) or ``alap`` (as late as possible within
    ``budget``, default grid.L). ``shuffle`` randomly permutes cells within a layer and
    ``swap`` randomly orders the two fan-ins: both are symmetries of the circuit, so
    training on random representatives teaches the symmetric posterior.
    """
    aig = aig.prune()
    if aig.n != grid.n or aig.m != grid.m:
        raise ValueError("grid/AIG arity mismatch")
    rng = rng or np.random.default_rng()
    Lb = grid.L if budget is None else budget
    level = levelize(aig)
    if aig.num_gates and max(level) > Lb:
        return None
    if placement == "alap" and aig.num_gates:
        # latest layer such that every fan-out is strictly later; outputs at Lb+1
        layer = [Lb] * aig.num_gates
        base = aig.n + 1
        for k in reversed(range(aig.num_gates)):
            for lit in aig.gates[k]:
                v = lit >> 1
                if v >= base:
                    layer[v - base] = min(layer[v - base], layer[k] - 1)
        level = layer
    by_layer: List[List[int]] = [[] for _ in range(grid.L + 1)]
    for k, l in enumerate(level):
        by_layer[l].append(k)
    if any(len(c) > grid.W for c in by_layer):
        return None
    cell_of = {}
    for l in range(1, grid.L + 1):
        ks = by_layer[l]
        cells = rng.permutation(grid.W)[: len(ks)] if shuffle else np.arange(len(ks))
        for k, w in zip(ks, cells):
            cell_of[k] = grid.cell_node(l, int(w))

    def cand(lit: int) -> int:
        v = lit >> 1
        node = v if v <= aig.n else cell_of[v - aig.n - 1]
        return 2 * node + (lit & 1)

    x = np.full(grid.num_vars, grid.null, dtype=np.int64)
    first = 1 + grid.n
    for k, (a, b) in enumerate(aig.gates):
        ca, cb = cand(a), cand(b)
        if swap and rng.random() < 0.5:
            ca, cb = cb, ca
        v = 2 * (cell_of[k] - first)
        x[v], x[v + 1] = ca, cb
    off = 2 * grid.L * grid.W
    for j, o in enumerate(aig.outputs):
        x[off + j] = cand(o)
    return x


def decode(x: np.ndarray, grid: Grid, prune: bool = True) -> AIG:
    """Any fully assigned state -> valid AIG (NULL cells read as constant FALSE)."""
    aig = AIG(grid.n)
    lit_of = {0: 0}
    for i in range(grid.n):
        lit_of[1 + i] = 2 * (i + 1)
    first = 1 + grid.n

    def lit(c: int) -> int:
        if c == grid.null:
            return 0
        node, pol = c >> 1, c & 1
        return lit_of.get(node, 0) ^ pol            # NULL cell -> FALSE (then ^ pol)

    for l in range(1, grid.L + 1):
        for w in range(grid.W):
            node = grid.cell_node(l, w)
            v = 2 * (node - first)
            a, b = int(x[v]), int(x[v + 1])
            if a == grid.null or b == grid.null:
                continue
            lit_of[node] = aig.add_and(lit(a), lit(b))
    off = 2 * grid.L * grid.W
    aig.outputs = [lit(int(x[off + j])) for j in range(grid.m)]
    return aig.prune() if prune else aig


def grid_for(refs: dict, L: Optional[int] = None, W: Optional[int] = None,
             quantile: float = 1.0) -> Tuple[Grid, dict]:
    """Choose (L, W) covering the references (ASAP placement). Returns the grid and
    coverage statistics. ``quantile < 1`` trades coverage for a smaller grid."""
    from .data.store import row_aig
    S = len(refs["func_id"])
    depths = np.zeros(S, dtype=np.int64)
    widths = np.zeros(S, dtype=np.int64)
    for i in range(S):
        a = row_aig(refs, i)
        lev = levelize(a)
        depths[i] = max(lev) if lev else 0
        widths[i] = np.bincount(lev).max() if lev else 0
    L = L or int(max(1, np.quantile(depths, quantile)))
    W = W or int(max(1, np.quantile(widths, quantile)))
    cover = float(np.mean((depths <= L) & (widths <= W)))
    return Grid(refs["n"], refs["m"], L, W), {"L": L, "W": W, "coverage": cover,
                                              "max_depth": int(depths.max()), "max_width": int(widths.max())}
