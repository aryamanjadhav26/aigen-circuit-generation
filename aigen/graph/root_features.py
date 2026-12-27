"""Hand-made root features for choosing where the fixing loop edits (E072's ten, E074's six requirement counts) and the
small ranker that scores roots from them.

For every live cell and the output (key -1) of a grid state:

* the ten raw features of E072: wrong rows the root reaches, observed right rows, rows no function there can fix
  (neither), layer, is-output, live readers, distance to the output, the circuit's wrong rows and depth, required rows;
* six requirement counts (E074): rows required 0, required 1, either, neither, the root's current local cost, the cost
  of the best constant there.

Counts are divided by the number of rows R, layers by L + 1 or L, so one ranker applies to four and six inputs.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from .debug_loop import Circuit, int_of, pc

RAW = 10
REQ = 6


def dist_to_output(c: Circuit) -> Dict[int, int]:
    """Longest path (in gates) from each live cell to the output (E072)."""
    d = {}
    out_node = int(c.x[c.out_var]) >> 1
    order = sorted(np.flatnonzero(c.live), reverse=True)
    for k in order:
        node = 1 + c.n + k
        best = 0 if node == out_node else -1
        for j in order:
            if j <= k or j not in d:
                continue
            if (int(c.x[2 * j]) >> 1) == node or (int(c.x[2 * j + 1]) >> 1) == node:
                best = max(best, d[j] + 1)
        d[k] = max(best, 0)
    return d


def raw_features(c: Circuit, reqs: Optional[dict] = None, reach: Optional[Dict[int, int]] = None) -> Dict[int, np.ndarray]:
    """{root key: (RAW,) float32} for every live cell and the output (-1). ``reach`` (wrong rows each root reaches)
    defaults to the requirement's care rows on the wrong rows, which is ``Target.gain``."""
    reqs = reqs if reqs is not None else c.requirements()
    n, L, W, R = c.n, c.L, c.W, c.R
    dist = dist_to_output(c)
    live_vars = np.concatenate([np.flatnonzero(np.repeat(c.live, 2)), [c.out_var]])
    readers = np.bincount((c.x[live_vars] >> 1).clip(max=c.S), minlength=c.S + 1)
    depth = c.live_depth()
    out = {}
    for k, r in reqs.items():
        rc = reach[k] if reach is not None else pc(r.care & c.err)
        node = c.S if k < 0 else 1 + n + k
        out[k] = np.array([rc / R, pc(r.care & ~c.err & c.imask) / R, pc(r.neither) / R,
                           (L + 1 if k < 0 else k // W + 1) / (L + 1), float(k < 0), (readers[node] if k >= 0 else 0) / 10,
                           (0 if k < 0 else dist.get(k, 0)) / L, c.wrong / R, depth / L, pc(r.care) / R], np.float32)
    return out


def requirement_counts(c: Circuit, reqs: dict) -> Dict[int, np.ndarray]:
    """{root key: (REQ,) float32}: required-0, required-1, either, neither rows, current local cost, best constant's."""
    R = c.R
    out = {}
    for k, r in reqs.items():
        cur = c.out if k < 0 else int_of(c.wcols[c.cell_node(k)])
        cost = r.cost(cur) - r.best_cost()
        const = min(pc(r.req1), pc(r.req0))
        out[k] = np.array([pc(r.req0) / R, pc(r.req1) / R, pc(r.either) / R, pc(r.neither) / R, cost / R, const / R],
                          np.float32)
    return out


def root_features(c: Circuit, reqs: Optional[dict] = None) -> Tuple[List[int], np.ndarray]:
    """(root keys, features (J, RAW + REQ)) for every live cell and the output."""
    reqs = reqs if reqs is not None else c.requirements()
    raw = raw_features(c, reqs)
    cnt = requirement_counts(c, reqs)
    keys = sorted(reqs)
    return keys, np.stack([np.concatenate([raw[k], cnt[k]]) for k in keys])


class Ranker(nn.Module):
    """E072's probe shape: one hidden layer, a regression head (gain per gate) and a class head."""

    def __init__(self, d_in: int, hidden: int, n_cls: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, hidden), nn.GELU(), nn.Linear(hidden, 1 + n_cls))

    def forward(self, f):
        o = self.net(f)
        return o[:, 0], o[:, 1:]


class RankerScorer:
    """``scorer(circ, targets) -> scores`` for ``run_loop(localize="ranker")`` from a saved ranker."""

    def __init__(self, path: str):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.mu, self.sd = np.asarray(ck["mu"], np.float32), np.asarray(ck["sd"], np.float32)
        self.net = Ranker(int(ck["d_in"]), int(ck["hidden"]), int(ck["n_cls"]))
        self.net.load_state_dict(ck["model"])
        self.net.eval()

    @torch.no_grad()
    def __call__(self, circ: Circuit, targets) -> np.ndarray:
        keys, F = root_features(circ)
        pos = {k: i for i, k in enumerate(keys)}
        X = torch.from_numpy((F - self.mu) / self.sd).float()
        p = self.net(X)[0].numpy()
        return np.array([p[pos[t.cell if t.kind == "cell" else -1]] for t in targets])
