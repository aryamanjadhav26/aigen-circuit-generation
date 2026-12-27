"""Edit-shaped noise for training the whole-graph generator (docs/edit_noise/README.md).

The forward process replaces independent per-wire noise. For a FULL-mode reference x1 at noise level t:

1. **Edits.** K = max(1, Binomial(kmax, 1 - t)) structural edits from ``aigen.graph.edits`` (remove a gate,
   remove a cone, insert a stray gate, re-wire a small window, move or invert a wire).
2. **Scrub.** Cells that held a reference gate and no longer reach the output get fresh uniform wires, so a
   removed gate's old wiring never survives in a dead cell (it would leak the answer).
3. **Path to the prior** at t = 0:
   * ``uniform``: every wire is redrawn uniformly with probability (1 - t) ** power; at t = 0 this is the
     uniform source of the old sampler.
   * ``empty``:  cones are deleted until floor(t ** power * live gates) remain; with none left the output
     points at the best constant or input, which is the empty start of the sampler.
4. **Canonical rebuild placement.** A reference gate that is dead in the corrupted state must be rebuilt in a
   free cell; which free cell of its layer is arbitrary. The target relabels such gates into the
   lowest-numbered cells of their layer that are dead in the corrupted state (a within-layer permutation of
   the reference, which is an equivalent circuit), so the target is a function of the corrupted state.

Returns the target x1 (free cells hold filler), the corrupted state xt, t, target_on (cells with a target
gate) and ``touched`` (target variables whose value differs between xt and x1). Everything is numpy and runs
in the data-loader workers.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import torch

from ..aig import pi_tables
from ..layered import Grid
from .edits import EDITS, State, cone_delete, corrupt_edits
from .grid import FULL, GridSpec, allowed_mask

DEFAULTS = {"kind": "wire", "prior": "uniform", "kmax": 10, "kinds": list(EDITS), "power": None,
            "sampler": "wire", "balance": True}


def noise_cfg(meta: dict) -> dict:
    """The noise settings of a run (old checkpoints: per-wire noise)."""
    cfg = dict(DEFAULTS, **(meta.get("noise") or {}))
    if cfg["power"] is None:
        cfg["power"] = 3.0 if cfg["prior"] == "uniform" else 1.0
    return cfg


class EditNoise:
    def __init__(self, grid: Grid, cfg: dict):
        self.g, self.cfg = grid, cfg
        self.spec = GridSpec.build(grid, "cpu")
        self.LW = grid.L * grid.W
        self.out_var = 2 * self.LW
        self.node_layer = grid.node_layer()
        R = 1 << grid.n
        self.pis = [np.array([(t >> r) & 1 for r in range(R)], dtype=bool) for t in pi_tables(grid.n)]
        self._legal: Dict[bytes, list] = {}

    def legal(self, cell_on: np.ndarray):
        key = cell_on.tobytes()
        if key not in self._legal:
            on = torch.from_numpy(cell_on[None].astype(bool))
            A = allowed_mask(self.spec, on, FULL, False)[0].numpy()
            self._legal[key] = [np.flatnonzero(A[v, :-1]) for v in range(A.shape[0])]
        return self._legal[key]

    def best_literal(self, tt: np.ndarray) -> int:
        """Constant or input literal with the fewest wrong rows (the empty circuit's output)."""
        tt = np.asarray(tt, dtype=bool).reshape(-1)
        cands = [(0, np.zeros_like(tt)), (1, np.ones_like(tt))]
        cands += [(2 * (1 + i) + p, self.pis[i] ^ bool(p)) for i in range(self.g.n) for p in (0, 1)]
        return min(cands, key=lambda c: int((c[1] != tt).sum()))[0]

    def _redraw(self, x, cells, legal, rng):
        for c in cells:
            for v in (2 * c, 2 * c + 1):
                if len(legal[v]):
                    x[v] = rng.choice(legal[v])

    def __call__(self, x1_null: np.ndarray, cell_on: np.ndarray, tt: np.ndarray, rng, t: Optional[float] = None) -> dict:
        g, cfg = self.g, self.cfg
        on = cell_on.reshape(-1).astype(bool)
        legal = self.legal(cell_on)
        null = g.null
        target_on = (x1_null[0:2 * self.LW:2] != null)
        x1 = x1_null.copy()
        for v in np.flatnonzero(x1 == null):
            if len(legal[v]):
                x1[v] = rng.choice(legal[v])
        t = float(rng.random()) if t is None else float(t)
        # 1. edits
        k = max(1, int(rng.binomial(cfg["kmax"], 1.0 - t)))
        xt, _, _ = corrupt_edits(g, x1, k, cfg["kinds"], rng, on=on)
        # 3. path to the prior
        if cfg["prior"] == "uniform":
            p = (1.0 - t) ** cfg["power"]
            for v in np.flatnonzero(rng.random(len(xt)) < p):
                if len(legal[v]):
                    xt[v] = rng.choice(legal[v])
        else:
            live0 = int(State(g, x1, on).live.sum())
            keep = int(np.floor(t ** cfg["power"] * live0))
            for _ in range(4 * self.LW):
                s = State(g, xt, on)
                if s.live.sum() <= keep:
                    break
                res = cone_delete(s, rng, max_cells=self.LW)
                if res is None:
                    break
                xt = res[0]
            if not State(g, xt, on).live.any():
                xt[self.out_var] = self.best_literal(tt)
        # 2. scrub: reference cells that are dead now hold fresh wires
        live_t = State(g, xt, on).live
        dead_ref = np.flatnonzero(target_on & ~live_t)
        self._redraw(xt, dead_ref, legal, rng)
        # 4. canonical rebuild placement
        x1, target_on = self.relabel(x1, target_on, live_t, on)
        both = np.concatenate([np.repeat(target_on, 2), [True]])
        touched = both & (xt != x1)
        return {"x1": x1, "xt": xt, "t": np.float32(t), "target_on": target_on.reshape(g.L, g.W),
                "touched": touched}

    def relabel(self, x1, target_on, live_t, on):
        """Move reference gates that are dead in the corrupted state to the lowest-numbered dead cells of their
        layer (a within-layer permutation, so the target stays an equivalent circuit)."""
        g, W = self.g, self.g.W
        perm = np.arange(self.LW)
        for layer in range(g.L):
            cells = np.arange(layer * W, (layer + 1) * W)
            free = cells[on[cells] & ~live_t[cells]]
            moving = free[target_on[free]]
            if not len(moving):
                continue
            others = free[~target_on[free]]
            perm[np.concatenate([moving, others])] = free           # free is sorted: rebuilt gates go first
        if (perm == np.arange(self.LW)).all():
            return x1, target_on
        node_map = np.arange(g.num_src)
        node_map[1 + g.n + np.arange(self.LW)] = 1 + g.n + perm
        lit = lambda a: np.where(a == g.null, a, 2 * node_map[np.minimum(a >> 1, g.num_src - 1)] + (a & 1))  # noqa: E731
        y = x1.copy()
        y[self.out_var:] = lit(x1[self.out_var:])
        src = np.arange(self.LW)
        y[2 * perm[src]] = lit(x1[2 * src])
        y[2 * perm[src] + 1] = lit(x1[2 * src + 1])
        new_on = np.zeros_like(target_on)
        new_on[perm] = target_on
        return y, new_on


# ----------------------------------------------------------------------------- re-damage sampler
_POOL = {"pool": None, "size": 0}
_WORKER: Dict[tuple, "EditNoise"] = {}


def _redamage_one(job):
    """Worker: (grid dims, noise cfg items, x (V,), cell_on (L, W), tt (m, R), t, seed) -> corrupted x."""
    dims, items, x, cell_on, tt, t, seed = job
    key = (dims, items)
    if key not in _WORKER:
        _WORKER[key] = EditNoise(Grid(*dims), dict(items))
    noise = _WORKER[key]
    g = noise.g
    x1 = np.asarray(x, dtype=np.int64).copy()
    live = State(g, x1, cell_on.reshape(-1)).live
    for c in np.flatnonzero(~live):                          # cells the prediction does not use are free space
        x1[2 * c] = x1[2 * c + 1] = g.null
    return noise(x1, cell_on, tt, np.random.default_rng(seed), t=t)["xt"]


def redamage_batch(grid: Grid, cfg: dict, xs: np.ndarray, cell_on: np.ndarray, tt: np.ndarray, t: float,
                   seed: int) -> np.ndarray:
    """Corrupt every predicted circuit in ``xs`` (B, V) with the training noise at level ``t``: the matched
    reverse step of edit-shaped noise (predict the clean circuit, then re-damage it to the next noise level).
    Runs on a persistent pool of spawned CPU workers (safe next to CUDA), serially on one CPU."""
    import multiprocessing as mp
    import os
    dims = (grid.n, grid.m, grid.L, grid.W)
    items = tuple(sorted((k, tuple(v) if isinstance(v, list) else v) for k, v in cfg.items()))
    jobs = [(dims, items, xs[i], cell_on[i], tt[i], t, (seed * 1000003 + i) & 0x7FFFFFFF) for i in range(len(xs))]
    workers = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
    if workers < 2 or len(jobs) < 8:
        return np.stack([_redamage_one(j) for j in jobs])
    if _POOL["pool"] is None:
        _POOL["pool"] = mp.get_context("spawn").Pool(workers)
        _POOL["size"] = workers
    return np.stack(_POOL["pool"].map(_redamage_one, jobs, chunksize=max(1, len(jobs) // (4 * workers))))
