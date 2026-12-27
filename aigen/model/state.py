"""Batched circuit state shared by training (teacher forcing) and sampling.

Node indexing equals AIGER variable numbering: node 0 = constant FALSE, nodes 1..n = PIs,
node n+1+k = gate k. A *literal index* is ``2*node + polarity`` (= the AIGER literal).
Gates are stored in creation order, which is topological, and in ``layer`` mode also
layer-major (ASAP), so a gate's operands always have smaller node indices.

State tensors (B = batch, G = gate capacity, R = 2**n rows, m outputs):

=================  ==============  ==============================================
``gates``          (B, G, 2) long  operand literals of each gate slot (0 if empty)
``gate_layer``     (B, G) long     layer (= ASAP level) of each gate
``gate_valid``     (B, G) bool     gate exists / is revealed
``tt``             (B, m, R) bool  target truth tables
``cur_layer``      (B,) long       layer being generated (layer mode)
``cur_count``      (B,) long       gates already placed in the current layer
=================  ==============  ==============================================
"""
from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Optional

import torch

LAYER, TOPO = "layer", "topo"


def pi_columns(n: int, device=None) -> torch.Tensor:
    """(n, R) bool: column of PI i on row r is (r >> i) & 1."""
    r = torch.arange(1 << n, device=device)
    return ((r[None, :] >> torch.arange(n, device=device)[:, None]) & 1).bool()


@dataclass
class State:
    n: int
    gates: torch.Tensor
    gate_layer: torch.Tensor
    gate_valid: torch.Tensor
    tt: torch.Tensor
    cur_layer: torch.Tensor
    cur_count: torch.Tensor

    @property
    def B(self) -> int:
        return self.gates.shape[0]

    @property
    def G(self) -> int:
        return self.gates.shape[1]

    @property
    def N(self) -> int:
        return 1 + self.n + self.G

    def to(self, device) -> "State":
        kw = {f.name: getattr(self, f.name) for f in fields(self)}
        for k, v in kw.items():
            if torch.is_tensor(v):
                kw[k] = v.to(device)
        return State(**kw)

    # ------------------------------------------------------------------ nodes
    def node_valid(self) -> torch.Tensor:
        head = torch.ones(self.B, 1 + self.n, dtype=torch.bool, device=self.gates.device)
        return torch.cat([head, self.gate_valid], 1)

    def node_layer(self) -> torch.Tensor:
        head = torch.zeros(self.B, 1 + self.n, dtype=torch.long, device=self.gates.device)
        return torch.cat([head, self.gate_layer], 1)

    def node_type(self) -> torch.Tensor:
        """0 const, 1 PI, 2 gate."""
        t = torch.full((self.B, self.N), 2, dtype=torch.long, device=self.gates.device)
        t[:, 0] = 0
        t[:, 1:1 + self.n] = 1
        return t


def simulate(st: State) -> torch.Tensor:
    """Exact columns of every node, (B, N, R) bool. Invalid gates are simulated too
    (their operands are real nodes) and must be masked by the caller."""
    B, G, n = st.B, st.G, st.n
    R = 1 << n
    dev = st.gates.device
    cols = torch.zeros(B, 1 + n + G, R, dtype=torch.bool, device=dev)
    cols[:, 1:1 + n] = pi_columns(n, dev)[None]
    lits = st.gates.clamp(min=0)
    for k in range(G):
        a, b = lits[:, k, 0], lits[:, k, 1]
        ca = cols[torch.arange(B, device=dev), a >> 1] ^ (a & 1).bool()[:, None]
        cb = cols[torch.arange(B, device=dev), b >> 1] ^ (b & 1).bool()[:, None]
        cols[:, 1 + n + k] = ca & cb
    return cols


def literal_columns(cols: torch.Tensor) -> torch.Tensor:
    """(B, N, R) -> (B, 2N, R): literal 2v is column v, literal 2v+1 its complement."""
    B, N, R = cols.shape
    return torch.stack([cols, ~cols], 2).reshape(B, 2 * N, R)


def legal_pairs(st: State, mode: str = LAYER) -> torch.Tensor:
    """(B, 2N, 2N) bool over unordered literal pairs (i < j).

    A pair is legal iff both literals are existing non-constant nodes on different
    nodes, the pair is not already a gate (structural hashing), and, in layer mode, both
    operands lie in layers < current layer with at least one in the layer directly below.
    """
    B, N = st.B, st.N
    dev = st.gates.device
    nv = st.node_valid().clone()
    nv[:, 0] = False                                           # no constant operands
    lay = st.node_layer()
    if mode == LAYER:
        cl = st.cur_layer[:, None]
        ok_node = nv & (lay < cl)
        prev_node = ok_node & (lay == cl - 1)
    else:
        ok_node = nv
        prev_node = nv
    ok = ok_node.repeat_interleave(2, 1)                       # (B, 2N)
    prev = prev_node.repeat_interleave(2, 1)
    node_of = torch.arange(2 * N, device=dev) >> 1
    upper = torch.triu(torch.ones(2 * N, 2 * N, dtype=torch.bool, device=dev), 1)
    diff_node = node_of[:, None] != node_of[None, :]
    legal = (ok[:, :, None] & ok[:, None, :] & (prev[:, :, None] | prev[:, None, :])
             & (upper & diff_node)[None])
    # structural duplicates
    a, b = st.gates[..., 0].clamp(min=0), st.gates[..., 1].clamp(min=0)
    lo, hi = torch.minimum(a, b), torch.maximum(a, b)
    flat = legal.view(B, -1)
    idx = (lo * 2 * N + hi).masked_fill(~st.gate_valid, 0)
    keep = torch.ones_like(flat)
    keep.scatter_(1, idx, ~st.gate_valid)                      # valid gates -> False
    # position 0 (pair (0,0)) is never legal anyway, so masked writes there are harmless
    return (flat & keep).view(B, 2 * N, 2 * N)


def pair_index(a: torch.Tensor, b: torch.Tensor, N: int) -> torch.Tensor:
    lo, hi = torch.minimum(a, b), torch.maximum(a, b)
    return lo * 2 * N + hi


def unpair(idx: torch.Tensor, N: int):
    return idx // (2 * N), idx % (2 * N)


def best_literal_errors(tt: torch.Tensor, n: int) -> torch.Tensor:
    """(B, m, R) targets -> (B,) min over {0, 1, x_i, !x_i} (per output, summed) of wrong
    bits: the 'best trivial circuit' denominator of normalised error."""
    R = 1 << n
    pis = pi_columns(n, tt.device).float()                    # (n, R)
    t = tt.float()
    ones = t.sum(-1)                                           # (B, m)
    err_const = torch.minimum(ones, R - ones)
    agree = t @ pis.T + (1 - t) @ (1 - pis.T)                  # (B, m, n): rows equal
    err_lit = torch.minimum(R - agree, agree).min(-1).values
    return torch.minimum(err_const, err_lit).sum(-1)
