"""Edit-shaped corruption of a FULL-mode grid state: small structural edits instead of independent wires.

Every edit works on one state ``x`` (numpy, the layout of ``aigen.graph.grid``: two fan-in slots per cell,
cell-major, then the output pointer) and returns ``(x_new, touched)`` with ``touched`` the variables it
changed, or ``None`` when it cannot apply here. The catalogue follows the design-error literature
(docs/edit_noise_brainstorm_2026-11-10.md): Veneris & Hajj's error types, eSLIM's sub-circuit windows and
ABC's fanout-free cones.

* ``polarity``     invert one live wire (an inverter added or removed).
* ``rewire``       move one live wire to another signal (a misplaced wire).
* ``bypass``       remove a gate: its readers take one of its inputs (a missing gate).
* ``insert``       add a gate in an unused cell between a wire and its reader: u becomes u AND v (an extra gate).
* ``cone_delete``  remove a gate together with the gates only it uses (its fanout-free cone); its readers take
                   another signal.
* ``window``       pick a live gate, grow a group of up to ``max_cells`` gates over the gates it feeds (random
                   inclusion, as eSLIM does), and re-wire every gate in the group from the group's own inputs.

Signals an edit may use are the inputs and live cells (cells the output reads); cells the output does not read
hold junk and only serve as free space for ``insert``. Layers are respected, so every result is legal under
``allowed_mask(..., FULL, False)`` and depth stays within the grid.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from ..layered import Grid

EDITS = ("polarity", "rewire", "bypass", "insert", "cone_delete", "window")


class State:
    """Structure of one state: live cells, readers, layers."""

    def __init__(self, grid: Grid, x, on: Optional[np.ndarray] = None):
        self.g = grid
        self.n, self.L, self.W = grid.n, grid.L, grid.W
        self.LW = grid.L * grid.W
        self.out_var = 2 * self.LW
        self.x = np.asarray(x, dtype=np.int64)
        self.node_layer = grid.node_layer()
        self.on = np.ones(self.LW, dtype=bool) if on is None else np.asarray(on, dtype=bool).reshape(-1)
        self.live = self.reach()

    def cell_node(self, c: int) -> int:
        return 1 + self.n + c

    def node_cell(self, node: int) -> int:
        return node - 1 - self.n

    def var_layer(self, v: int) -> int:
        """Layer of the node that reads variable v (L + 1 for the output)."""
        return self.L + 1 if v == self.out_var else v // 2 // self.W + 1

    def reach(self, skip: Optional[int] = None) -> np.ndarray:
        """Cells the output reaches, not passing through cell ``skip``."""
        live = np.zeros(self.LW, dtype=bool)
        stack = [int(self.x[self.out_var]) >> 1]
        while stack:
            c = self.node_cell(stack.pop())
            if 0 <= c < self.LW and not live[c] and c != skip:
                live[c] = True
                stack += [int(self.x[2 * c]) >> 1, int(self.x[2 * c + 1]) >> 1]
        return live

    def live_vars(self) -> np.ndarray:
        cells = np.flatnonzero(self.live)
        return np.concatenate([np.stack([2 * cells, 2 * cells + 1], 1).ravel(), [self.out_var]]).astype(np.int64)

    def readers(self, c: int) -> np.ndarray:
        """Variables of live cells (and the output) that read cell c."""
        node = self.cell_node(c)
        hit = np.flatnonzero((self.x >> 1) == node)
        return np.array([v for v in hit if v == self.out_var or self.live[v // 2]], dtype=np.int64)

    def signals(self, below: int, exclude: Optional[np.ndarray] = None) -> np.ndarray:
        """Nodes usable as gate inputs below layer ``below``: the inputs and live cells (never the constant)."""
        cells = np.flatnonzero(self.live if exclude is None else self.live & ~exclude)
        nodes = np.concatenate([np.arange(1, 1 + self.n), 1 + self.n + cells])
        return nodes[self.node_layer[nodes] < below]

    def mffc(self, c: int) -> np.ndarray:
        """Cell c's fanout-free cone: live cells that only reach the output through c (c included)."""
        return self.live & ~self.reach(skip=c)


def _lit(rng, nodes) -> int:
    return 2 * int(rng.choice(nodes)) + int(rng.integers(2))


def polarity(s: State, rng) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    v = int(rng.choice(s.live_vars()))
    x = s.x.copy()
    x[v] ^= 1
    return x, np.array([v])


def rewire(s: State, rng) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    v = int(rng.choice(s.live_vars()))
    nodes = s.signals(s.var_layer(v)) if v != s.out_var else np.concatenate([[0], s.signals(s.L + 1)])
    nodes = nodes[nodes != s.x[v] >> 1]
    if not len(nodes):
        return None
    x = s.x.copy()
    x[v] = _lit(rng, nodes)
    return x, np.array([v])


def bypass(s: State, rng) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    cells = np.flatnonzero(s.live)
    if not len(cells):
        return None
    c = int(rng.choice(cells))
    lit_in = int(s.x[2 * c + int(rng.integers(2))])
    rd = s.readers(c)
    x = s.x.copy()
    x[rd] = lit_in ^ (x[rd] & 1)
    return x, rd


def insert(s: State, rng, tries: int = 8) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    free = np.flatnonzero(~s.live & s.on)               # only cells that exist under the depth budget
    if not len(free):
        return None
    lv = s.live_vars()
    for _ in range(tries):
        v = int(rng.choice(lv))
        u = int(s.x[v])
        lo, hi = int(s.node_layer[u >> 1]), s.var_layer(v)
        room = free[(free // s.W + 1 > lo) & (free // s.W + 1 < hi)]
        if u >> 1 == 0 or not len(room):
            continue
        f = int(rng.choice(room))
        others = s.signals(f // s.W + 1)
        others = others[others != u >> 1]
        if not len(others):
            continue
        x = s.x.copy()
        x[2 * f], x[2 * f + 1] = u, _lit(rng, others)
        x[v] = 2 * s.cell_node(f) + (int(s.x[v]) & 1)
        return x, np.array([2 * f, 2 * f + 1, v])
    return None


def cone_delete(s: State, rng, max_cells: int = 6) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    cells = np.flatnonzero(s.live)
    rng.shuffle(cells)
    for c in cells[:8]:
        c = int(c)
        cone = s.mffc(c)
        if cone.sum() > max_cells:
            continue
        rd = s.readers(c)
        lim = min(s.var_layer(int(v)) for v in rd)
        nodes = s.signals(lim, exclude=cone)
        if lim > s.L:                                        # the output may also take the constant
            nodes = np.concatenate([[0], nodes])
        if not len(nodes):
            continue
        x = s.x.copy()
        x[rd] = _lit(rng, nodes) ^ (x[rd] & 1)
        return x, rd
    return None


def window(s: State, rng, max_cells: int = 6, p_grow: float = 0.5) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    cells = np.flatnonzero(s.live)
    if not len(cells):
        return None
    root = int(rng.choice(cells))
    group, queue = [root], [root]
    while queue and len(group) < max_cells:
        c = queue.pop(0)
        for v in s.readers(c):
            if v == s.out_var:
                continue
            r = int(v) // 2
            if r not in group and len(group) < max_cells and rng.random() < p_grow:
                group.append(r)
                queue.append(r)
    inside = np.zeros(s.LW, dtype=bool)
    inside[group] = True
    ins = {int(s.x[v]) >> 1 for c in group for v in (2 * c, 2 * c + 1)
           if not (0 <= s.node_cell(int(s.x[v]) >> 1) < s.LW and inside[s.node_cell(int(s.x[v]) >> 1)])}
    pool = np.array(sorted(ins | set(range(1, 1 + s.n)) | {s.cell_node(c) for c in group}), dtype=np.int64)
    pool = pool[pool != 0]
    x = s.x.copy()
    touched = []
    for c in sorted(group):
        nodes = pool[s.node_layer[pool] < c // s.W + 1]
        if not len(nodes):
            return None
        for v in (2 * c, 2 * c + 1):
            x[v] = _lit(rng, nodes)
            touched.append(v)
    return x, np.array(touched)


APPLY: Dict[str, Callable] = {"polarity": polarity, "rewire": rewire, "bypass": bypass, "insert": insert,
                              "cone_delete": cone_delete, "window": window}


def corrupt_edits(grid: Grid, x, k: int, kinds, rng, weights=None, tries: int = 4, on=None):
    """Apply ``k`` edits drawn from ``kinds`` (with ``weights``) in sequence. Returns (x, touched variables,
    list of applied edit names). An edit that cannot apply is redrawn up to ``tries`` times, then skipped."""
    kinds = list(kinds)
    p = None if weights is None else np.asarray(weights, float) / np.sum(weights)
    x = np.asarray(x, dtype=np.int64).copy()
    touched: set = set()
    applied: List[str] = []
    for _ in range(k):
        for _ in range(tries):
            kind = kinds[int(rng.choice(len(kinds), p=p))]
            res = APPLY[kind](State(grid, x, on), rng)
            if res is not None:
                x, t = res
                touched.update(int(v) for v in t)
                applied.append(kind)
                break
    return x, np.array(sorted(touched), dtype=np.int64), applied
