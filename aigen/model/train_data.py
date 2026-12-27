"""Training data for E-base: ASAP-sorted references, NPN augmentation, and teacher-forced
partial states (order-agnostic / masked objective over the gates of one layer).

For each example (layer mode, research_provenance §2.2 "Loss"):
  draw a random NPN transform; draw a layer l ~ U{1..D_ref}; reveal every gate in layers
  < l and a uniformly random subset of r ~ U{0..W_l-1} gates of layer l; the target is one
  uniformly random *remaining* gate of layer l (plus the layer width W_l when r == 0).
  Because the state does not say which remaining gate was drawn, a perfect model spreads
  its probability evenly over the remaining gates: its top-1 accuracy is capped at
  E[1/remaining] and its CE is floored at E[log remaining] (docs/INVESTIGATION.md §3).
  ``rem`` lists all remaining gates so the trainer can report set accuracy and excess CE.

Topo mode (E002 order control): reveal a prefix of a random topological order of the
reference; the target is a uniformly random gate whose operands are all revealed.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import torch

from ..data.store import load_refs
from .state import LAYER, TOPO, State


# ------------------------------------------------------------------ references
def asap_sort(gates: np.ndarray, n: int):
    """Stable-sort gates by ASAP level and remap literals. Returns (gates, levels, perm)."""
    G = len(gates)
    lev = np.zeros(1 + n + G, dtype=np.int64)
    for k in range(G):
        a, b = gates[k]
        lev[1 + n + k] = 1 + max(lev[a >> 1], lev[b >> 1])
    glev = lev[1 + n:]
    order = np.argsort(glev, kind="stable")
    new_var = np.arange(1 + n + G)
    new_var[1 + n + order] = 1 + n + np.arange(G)

    def remap(lit):
        return 2 * new_var[lit >> 1] + (lit & 1)
    out = remap(gates[order])
    return out, glev[order], new_var


@dataclass
class RefSet:
    n: int
    m: int
    gates: np.ndarray      # (S, Gmax, 2) ASAP-sorted literals, -1 padded
    layer: np.ndarray      # (S, Gmax) ASAP level per gate
    num_gates: np.ndarray  # (S,)
    outs: np.ndarray       # (S, m)
    tt: np.ndarray         # (S, m, R) uint8
    depth: np.ndarray      # (S,)
    func_id: np.ndarray    # (S,)

    def __len__(self):
        return len(self.num_gates)

    def subset(self, idx) -> "RefSet":
        idx = np.asarray(idx)
        return RefSet(self.n, self.m, self.gates[idx], self.layer[idx], self.num_gates[idx],
                      self.outs[idx], self.tt[idx], self.depth[idx], self.func_id[idx])

    def max_width(self) -> int:
        w = 0
        for i in range(len(self)):
            g = self.num_gates[i]
            if g:
                w = max(w, int(np.bincount(self.layer[i, :g]).max()))
        return w


def load_refset(path: str, cache: bool = True) -> RefSet:
    """Load a reference file and ASAP-sort every circuit (cached next to the file)."""
    cpath = path[:-4] + ".asap.npz"
    if cache and os.path.exists(cpath) and os.path.getmtime(cpath) >= os.path.getmtime(path):
        z = np.load(cpath)
        return RefSet(int(z["n"]), int(z["m"]), z["gates"], z["layer"], z["num_gates"], z["outs"],
                      z["tt"], z["depth"], z["func_id"])
    d = load_refs(path)
    n, m = d["n"], d["m"]
    S, Gmax = d["gates"].shape[:2]
    gates = np.full((S, Gmax, 2), -1, dtype=np.int64)
    layer = np.zeros((S, Gmax), dtype=np.int64)
    outs = np.zeros((S, m), dtype=np.int64)
    for i in range(S):
        g = int(d["num_gates"][i])
        sg, sl, nv = asap_sort(d["gates"][i, :g].astype(np.int64), n)
        gates[i, :g], layer[i, :g] = sg, sl
        o = d["outs"][i].astype(np.int64)
        outs[i] = 2 * nv[o >> 1] + (o & 1)
    rs = RefSet(n, m, gates, layer, d["num_gates"].astype(np.int64), outs,
                d["tt_bits"].astype(np.uint8), d["depth"].astype(np.int64), d["func_id"])
    if cache:
        tmp = cpath + ".tmp.npz"
        np.savez(tmp, n=n, m=m, gates=gates, layer=layer, num_gates=rs.num_gates, outs=outs,
                 tt=rs.tt, depth=rs.depth, func_id=rs.func_id)
        os.replace(tmp, cpath)
    return rs


# ------------------------------------------------------------------ augmentation
def random_npn(n: int, m: int, rng: np.random.Generator):
    perm = rng.permutation(n)
    s = int(rng.integers(1 << n))
    o = rng.integers(0, 2, size=m)
    return perm, s, o


def npn_rowmap(n: int, perm, s: int) -> np.ndarray:
    r = np.arange(1 << n)
    y = np.zeros_like(r)
    for i in range(n):
        y |= (((r >> i) & 1) ^ ((s >> i) & 1)) << int(perm[i])
    return y


def apply_npn(gates, outs, tt, n, perm, s, o):
    """Same semantics as aigen.aig.transform_npn / aigen.truth.npn_transform."""
    table = np.arange(2 * (1 + n))                     # literal map for const/PI literals
    for i in range(n):
        old = int(perm[i]) + 1
        table[2 * old] = 2 * (i + 1) + ((s >> i) & 1)
        table[2 * old + 1] = table[2 * old] ^ 1

    def m_(lits):
        lits = lits.copy()
        small = (lits >= 0) & (lits < 2 * (1 + n))
        lits[small] = table[lits[small]]
        return lits
    rm = npn_rowmap(n, perm, s)
    return m_(gates), m_(outs) ^ o, tt[:, rm] ^ o[:, None].astype(np.uint8)


# ------------------------------------------------------------- teacher forcing
def make_example(rs: RefSet, i: int, rng: np.random.Generator, mode: str, augment: bool):
    n, m = rs.n, rs.m
    G = int(rs.num_gates[i])
    gates = rs.gates[i, :G]
    lay = rs.layer[i, :G]
    outs = rs.outs[i]
    tt = rs.tt[i]
    if augment:
        gates, outs, tt = apply_npn(gates, outs, tt, n, *random_npn(n, m, rng))
    valid = np.zeros(G, dtype=bool)
    if mode == LAYER:
        D = int(lay.max())
        l = int(rng.integers(1, D + 1))
        cand = np.flatnonzero(lay == l)
        cand = cand[rng.permutation(len(cand))]
        r = int(rng.integers(0, len(cand)))
        valid[lay < l] = True
        valid[cand[:r]] = True
        tgt = int(cand[r])
        rem = cand[r:]                       # every remaining gate is an equally correct answer
        cur_layer, cur_count, width = l, r, len(cand)
    else:
        order = random_topo_order(gates, n, rng)
        c = int(rng.integers(0, G))
        valid[order[:c]] = True
        known = np.concatenate([np.ones(1 + n, bool), valid])
        frontier = [k for k in range(G) if not valid[k]
                    and known[gates[k, 0] >> 1] and known[gates[k, 1] >> 1]]
        tgt = int(frontier[rng.integers(len(frontier))])
        rem = np.asarray(frontier)
        cur_layer, cur_count, width = 0, c, 0
    return dict(gates=gates, layer=lay, valid=valid, tt=tt, cur_layer=cur_layer,
                cur_count=cur_count, tgt=gates[tgt], rem=gates[rem], width=width,
                size_on=(mode == LAYER and cur_count == 0))


def random_topo_order(gates, n, rng):
    G = len(gates)
    key = rng.random(G)
    deps = [[v - 1 - n for v in (gates[k, 0] >> 1, gates[k, 1] >> 1) if v > n] for k in range(G)]
    done = np.zeros(G, bool)
    order = []
    for _ in range(G):
        ready = [k for k in range(G) if not done[k] and all(done[d] for d in deps[k])]
        k = min(ready, key=lambda q: key[q])
        done[k] = True
        order.append(k)
    return np.array(order)


def collate(examples, n: int) -> Dict[str, torch.Tensor]:
    B = len(examples)
    G = max(1, max(len(e["gates"]) for e in examples))
    m, R = examples[0]["tt"].shape
    gates = np.zeros((B, G, 2), dtype=np.int64)
    layer = np.zeros((B, G), dtype=np.int64)
    valid = np.zeros((B, G), dtype=bool)
    rmax = max(len(e["rem"]) for e in examples)
    rem = np.full((B, rmax, 2), -1, dtype=np.int64)
    for b, e in enumerate(examples):
        g = len(e["gates"])
        gates[b, :g], layer[b, :g], valid[b, :g] = e["gates"], e["layer"], e["valid"]
        rem[b, :len(e["rem"])] = e["rem"]
    t = lambda x: torch.from_numpy(np.asarray(x))  # noqa: E731
    return dict(
        gates=t(gates), gate_layer=t(layer), gate_valid=t(valid),
        tt=t(np.stack([e["tt"] for e in examples])).bool(),
        cur_layer=t([e["cur_layer"] for e in examples]).long(),
        cur_count=t([e["cur_count"] for e in examples]).long(),
        tgt=t(np.stack([e["tgt"] for e in examples])).long(),
        rem=t(rem).long(),
        width=t([e["width"] for e in examples]).long(),
        size_on=t([e["size_on"] for e in examples]).bool(),
    )


def batch_to_state(batch: Dict[str, torch.Tensor], n: int, device) -> State:
    return State(n, batch["gates"].to(device), batch["gate_layer"].to(device),
                 batch["gate_valid"].to(device), batch["tt"].to(device),
                 batch["cur_layer"].to(device), batch["cur_count"].to(device))


class TeacherForcing(torch.utils.data.IterableDataset):
    """Infinite stream of collated batches. Seeded by (seed, start_step, worker)."""

    def __init__(self, rs: RefSet, batch_size: int, mode: str, augment: bool, seed: int,
                 start_step: int = 0):
        self.rs, self.bs, self.mode, self.augment = rs, batch_size, mode, augment
        self.seed, self.start_step = seed, start_step
        self.idx = np.flatnonzero(rs.num_gates > 0)          # zero-gate functions need no model

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        wid = wi.id if wi else 0
        rng = np.random.default_rng([self.seed, self.start_step, wid])
        while True:
            pick = self.idx[rng.integers(0, len(self.idx), self.bs)]
            yield collate([make_example(self.rs, int(i), rng, self.mode, self.augment) for i in pick],
                          self.rs.n)
