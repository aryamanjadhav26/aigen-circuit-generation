"""Patch model (docs/patch_construction/README.md §3): encoder over the holed circuit, decoder over complete
patches.

**Tokens.** Token 0 is the hole (the erased window's root). Then the primary inputs, then every gate outside
the window, in variable order. Gates in the root's transitive fan-out show their structure but not their
table (it depends on what fills the hole). The hole token carries the requirement (care rows and required
values), the depth bound and the gate budget. Every available token also carries its agreement with the
requirement row by row.

**Edges** enter the encoder as a learned attention bias per head for four relations: reads(+), reads(-),
read-by(+), read-by(-). A reader of the root points at the hole token.

**Operands.** ``2*t + pol`` for an existing token t, ``2*(T + j) + pol`` for the j-th new gate (T = padded
token count). O = 2*(T + S) operands, with S new-gate slots (``PatchNetConfig.slots``; default ``MAX_GATES`` = 3,
the size of every four-input checkpoint; E088 builds S = 5 so larger patches can be sampled later). The budget a
hole allows (``kmax``) masks gates beyond it.

**Actions.** At each step the decoder either adds a gate, choosing an *unordered* pair of operands (so AND
input order never needs a convention), or ends with the root operand. Action index: pair (i < j) ->
i*O + j; root o -> O*O + o. A patch of G gates is G + 1 actions. Its probability is the sum over every gate
order that respects its dependencies (``holes.topo_orders``), so gate order needs no convention either. The
set loss is ``-log sum_{P in V} p(P)``; the single-patch loss is the same with V = {reference}.

Placement is not modelled: ``holes.install`` places the patch and redirects the root's readers.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..aig import AIG, full_mask
from .holes import MAX_GATES, NEW, Hole, canonical, make_hole, topo_orders

NEG = -1e9


# ------------------------------------------------------------------------------------- featurization
def feature_dim(n: int, D: int, slots: int = MAX_GATES) -> int:
    R = 1 << n
    return 4 + R + 1 + 3 * R + 3 * (D + 2) + 2 + (slots + 1)


def bits(v: int, R: int) -> np.ndarray:
    """Low ``R`` bits of ``v`` (bit r = row r). Pure-int, so 6-input (64-row) masks >= 2**63 don't overflow C long."""
    v = int(v) & ((1 << R) - 1)
    return np.unpackbits(np.frombuffer(v.to_bytes((R + 7) // 8, "little"), np.uint8),
                         bitorder="little")[:R].astype(np.float32)


@dataclass
class Example:
    feat: np.ndarray        # (T, F)
    edge: np.ndarray        # (T, T) int8
    tok_var: np.ndarray     # (T,) parent variable per token (-1 hole, -2 pad)
    lev: np.ndarray         # (T,) level (pad 99)
    avail: np.ndarray       # (T,) bool: may be an operand
    bound: int
    kmax: int


def featurize(h: Hole, T: int, care: Optional[int] = None, req: Optional[int] = None, kmax: Optional[int] = None,
              slots: int = MAX_GATES) -> Example:
    """Encoder inputs for one hole. ``care``/``req`` override the requirement (shuffled-spec control). ``kmax`` is the
    gate budget (default: the window size); ``slots`` the network's new-gate slots (sizes the budget one-hot)."""
    aig, n, D = h.aig, h.aig.n, h.depth_limit
    R = 1 << n
    care = h.care if care is None else care
    req = h.req if req is None else req
    base = n + 1
    wv = {base + g for g in h.window}
    root = h.root_var
    avail = set(h.avail)
    vals = aig.simulate_vars()
    from .holes import dist_to_output, transitive_fanout
    dist = dist_to_output(aig, stop=wv)              # on the holed circuit: nothing reaches the output via the window
    tfo = transitive_fanout(aig, root)
    toks = [-1] + list(range(1, base)) + [v for v in range(base, aig.num_vars) if v not in wv]
    if len(toks) > T:
        raise ValueError(f"circuit needs {len(toks)} tokens > T={T}")
    tix = {v: i for i, v in enumerate(toks)}
    tix[root] = 0
    kmax = h.size if kmax is None else int(kmax)
    if kmax > slots:
        raise ValueError(f"budget {kmax} exceeds the network's {slots} new-gate slots")
    Fd = feature_dim(n, D, slots)
    feat = np.zeros((T, Fd), np.float32)
    edge = np.zeros((T, T), np.int8)
    tok_var = np.full(T, -2, np.int64)
    lev = np.full(T, 99, np.int64)
    av = np.zeros(T, bool)
    cb, rb = bits(care, R), bits(req, R)
    o = aig.outputs[0]
    o_tab = 4
    o_known = o_tab + R
    o_match = o_known + 1
    o_care = o_match + R
    o_req = o_care + R
    o_lev = o_req + R
    o_dist = o_lev + D + 2
    o_out = o_dist + D + 2
    o_bound = o_out + 2
    o_k = o_bound + D + 2
    for i, v in enumerate(toks):
        tok_var[i] = v
        if v == -1:
            feat[i, 0] = 1
            feat[i, o_care:o_care + R] = cb
            feat[i, o_req:o_req + R] = (2 * rb - 1) * cb
            feat[i, o_bound + min(max(h.bound, 0), D + 1)] = 1
            feat[i, o_k + kmax] = 1
            lv, dv = h.levels[root], dist[root]
            if (o >> 1) == root:
                feat[i, o_out], feat[i, o_out + 1] = 1, o & 1
        else:
            known = v not in tfo
            feat[i, 1 if v < base else (2 if known else 3)] = 1
            if known:
                tb = bits(vals[v], R)
                feat[i, o_tab:o_tab + R] = 2 * tb - 1
                feat[i, o_known] = 1
            if v in avail:
                av[i] = True
                lev[i] = h.levels[v]
                agree = (tb == rb).astype(np.float32)
                feat[i, o_match:o_match + R] = (2 * agree - 1) * cb
            lv, dv = h.levels[v], dist[v]
            if (o >> 1) == v:
                feat[i, o_out], feat[i, o_out + 1] = 1, o & 1
            if v >= base:
                for lit in aig.gates[v - base]:
                    t = tix[lit >> 1]
                    edge[i, t] = 1 + (lit & 1)
                    edge[t, i] = 3 + (lit & 1)
        feat[i, o_lev + min(lv, D + 1)] = 1
        feat[i, o_dist + (D + 1 if dv < 0 else min(dv, D))] = 1
    return Example(feat, edge, tok_var, lev, av, h.bound, kmax)


def patch_actions(patch, ex: Example, T: int, slots: int = MAX_GATES) -> List[List[int]]:
    """Every action sequence (one per valid gate order) of a patch given in parent-variable operands."""
    O = 2 * (T + slots)
    tix = {int(v): i for i, v in enumerate(ex.tok_var) if v >= 0}

    def op(o):
        v = o >> 1
        return 2 * (T + v - NEW) + (o & 1) if v >= NEW else 2 * tix[v] + (o & 1)

    seqs = []
    for gates, root in topo_orders(patch):
        acts = []
        for a, b in gates:
            i, j = sorted((op(a), op(b)))
            acts.append(i * O + j)
        acts.append(O * O + op(root))
        seqs.append(acts)
    return seqs


def actions_to_patch(acts: Sequence[int], ex: Example, T: int, slots: int = MAX_GATES):
    """Decoded actions -> patch in parent-variable operands (None if malformed)."""
    O = 2 * (T + slots)

    def op(k):
        t, p = k // 2, k % 2
        if t >= T:
            return 2 * (NEW + t - T) + p
        v = int(ex.tok_var[t])
        return None if v < 0 else 2 * v + p

    gates = []
    for a in acts:
        a = int(a)
        if a >= O * O:
            r = op(a - O * O)
            if r is None or any(x is None for g in gates for x in g):
                return None
            return tuple(gates), r
        gates.append((op(a // O), op(a % O)))
    return None


# --------------------------------------------------------------------------------------------- batch
def collate(examples: List[Example], targets: Optional[List[List[List[List[int]]]]], T: int,
            slots: int = MAX_GATES) -> Dict[str, torch.Tensor]:
    """``targets[b]`` = list of patches, each a list of action sequences. Flattens sequences."""
    B = len(examples)
    out = {
        "feat": torch.from_numpy(np.stack([e.feat for e in examples])),
        "edge": torch.from_numpy(np.stack([e.edge for e in examples]).astype(np.int64)),
        "tok_on": torch.from_numpy(np.stack([e.tok_var != -2 for e in examples])),
        "lev": torch.from_numpy(np.stack([e.lev for e in examples])),
        "avail": torch.from_numpy(np.stack([e.avail for e in examples])),
        "bound": torch.tensor([e.bound for e in examples]),
        "kmax": torch.tensor([e.kmax for e in examples]),
    }
    if targets is not None:
        ex_id, pat_id, acts = [], [], []
        pid = 0
        for b, pats in enumerate(targets):
            for seqs in pats:
                for s in seqs:
                    ex_id.append(b)
                    pat_id.append(pid)
                    acts.append(s + [-1] * (slots + 1 - len(s)))
                pid += 1
        out["seq_ex"] = torch.tensor(ex_id)
        out["seq_pat"] = torch.tensor(pat_id)
        out["seq_act"] = torch.tensor(acts)
        out["pat_ex"] = torch.tensor([b for b, pats in enumerate(targets) for _ in pats])
    return out


# --------------------------------------------------------------------------------------------- model
@dataclass
class PatchNetConfig:
    feat: int
    T: int
    d: int = 256
    heads: int = 8
    layers: int = 6
    ff: int = 1024
    dec_layers: int = 2
    k: int = 64
    dropout: float = 0.1
    slots: int = MAX_GATES          # new-gate operand slots (a 3-slot network is every pre-E088 checkpoint)

    def to_dict(self):
        return asdict(self)


class EncLayer(nn.Module):
    def __init__(self, c: PatchNetConfig):
        super().__init__()
        self.h, self.dh = c.heads, c.d // c.heads
        self.n1, self.n2 = nn.LayerNorm(c.d), nn.LayerNorm(c.d)
        self.qkv = nn.Linear(c.d, 3 * c.d)
        self.o = nn.Linear(c.d, c.d)
        self.ff = nn.Sequential(nn.Linear(c.d, c.ff), nn.GELU(), nn.Linear(c.ff, c.d))
        self.drop = nn.Dropout(c.dropout)

    def forward(self, x, bias, key_on):
        B, T, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        s = q @ k.transpose(-1, -2) / math.sqrt(self.dh) + bias
        s = s.masked_fill(~key_on[:, None, None, :], NEG)
        a = torch.softmax(s, -1) @ v
        x = x + self.drop(self.o(a.transpose(1, 2).reshape(B, T, d)))
        return x + self.drop(self.ff(self.n2(x)))


def mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Linear(h, o))


class PatchNet(nn.Module):
    def __init__(self, c: PatchNetConfig):
        super().__init__()
        self.c = c
        self.T = c.T
        self.S = int(c.slots)
        self.O = 2 * (c.T + self.S)
        self.inp = nn.Linear(c.feat, c.d)
        self.edge_bias = nn.Embedding(5, c.heads)
        self.enc = nn.ModuleList([EncLayer(c) for _ in range(c.layers)])
        self.enc_norm = nn.LayerNorm(c.d)
        self.pol = nn.Embedding(2, c.d)
        self.gate_idx = nn.Embedding(self.S, c.d)
        self.gate_mlp = mlp(c.d, c.d, c.d)
        self.start = nn.Parameter(torch.zeros(c.d))
        self.step_pos = nn.Embedding(self.S + 1, c.d)
        dl = nn.TransformerDecoderLayer(c.d, c.heads, c.ff, c.dropout, batch_first=True, norm_first=True)
        self.dec = nn.TransformerDecoder(dl, c.dec_layers)
        self.q = nn.Linear(c.d, c.d)
        self.u = mlp(c.d, c.d, c.k)
        self.w = nn.Linear(c.k, 1)
        self.r = mlp(c.d, c.d, 1)

    def encode(self, b):
        x = self.inp(b["feat"])
        bias = self.edge_bias(b["edge"]).permute(0, 3, 1, 2)            # (B, heads, T, T)
        for layer in self.enc:
            x = layer(x, bias, b["tok_on"])
        return self.enc_norm(x)

    def step_logits(self, H, b, ex, acts, t):
        """Logits (S, O*O + O) of action t for S sequences (example ids ``ex``), prefix ``acts[:, :t]`` (all
        gate actions)."""
        S, O, T, dev = len(ex), self.O, self.T, H.device
        Hs = H[ex]                                                       # (S, T, d)
        E = torch.zeros(S, O, H.shape[-1], device=dev)
        E[:, :2 * T] = (Hs[:, :, None, :] + self.pol.weight[None, None]).reshape(S, 2 * T, -1)
        valid = torch.zeros(S, O, dtype=torch.bool, device=dev)
        valid[:, :2 * T] = b["avail"][ex].repeat_interleave(2, dim=1)
        lev = torch.full((S, O), 99, dtype=torch.long, device=dev)
        lev[:, :2 * T] = b["lev"][ex].repeat_interleave(2, dim=1)
        ar = torch.arange(S, device=dev)
        steps = [self.start.expand(S, -1)]
        for j in range(t):
            a = acts[:, j]
            i1, i2 = a // O, a % O
            g = self.gate_mlp(E[ar, i1] + E[ar, i2]) + self.gate_idx.weight[j]
            k = 2 * (T + j)
            E = E.clone()
            E[:, k] = g + self.pol.weight[0]
            E[:, k + 1] = g + self.pol.weight[1]
            gl = 1 + torch.maximum(lev[ar, i1], lev[ar, i2])
            lev = lev.clone()
            lev[:, k], lev[:, k + 1] = gl, gl
            valid = valid.clone()
            valid[:, k], valid[:, k + 1] = True, True
            steps.append(g)
        x = torch.stack(steps, 1) + self.step_pos.weight[:t + 1]
        causal = torch.triu(torch.ones(t + 1, t + 1, dtype=torch.bool, device=dev), 1)
        q = self.dec(x, Hs, tgt_mask=causal, memory_key_padding_mask=~b["tok_on"][ex])[:, -1]
        Z = E + self.q(q)[:, None]
        u = self.u(Z)                                                    # (S, O, k)
        pair = u @ u.transpose(1, 2) / math.sqrt(self.c.k) + self.w(u) + self.w(u).transpose(1, 2)
        bound = b["bound"][ex][:, None]
        kmax = b["kmax"][ex]
        idx = torch.arange(O, device=dev)
        pmask = valid[:, :, None] & valid[:, None, :] & (idx[:, None] < idx[None, :])[None]
        pmask &= ((idx[:, None] // 2) != (idx[None, :] // 2))[None]
        plev = 1 + torch.maximum(lev[:, :, None], lev[:, None, :])
        pmask &= plev <= bound[:, :, None]
        pmask &= (t < kmax)[:, None, None]
        root = self.r(Z).squeeze(-1)
        rmask = valid & (lev <= bound)
        logits = torch.cat([pair.masked_fill(~pmask, NEG).reshape(S, O * O), root.masked_fill(~rmask, NEG)], 1)
        return logits

    def loss(self, b):
        """-log sum over target patches of sum over their orders; mean over examples. Also returns per-example
        log-likelihood."""
        H = self.encode(b)
        ex, acts = b["seq_ex"], b["seq_act"]
        lp = torch.zeros(len(ex), device=H.device)
        for t in range(min(self.S + 1, acts.shape[1])):
            on = acts[:, t] >= 0
            if not on.any():
                break
            idx = torch.nonzero(on).squeeze(1)
            lg = torch.log_softmax(self.step_logits(H, b, ex[idx], acts[idx], t), -1)
            lp = lp.index_add(0, idx, lg.gather(1, acts[idx, t:t + 1]).squeeze(1))
        pat = segment_logsumexp(lp, b["seq_pat"], int(b["pat_ex"].shape[0]))
        exl = segment_logsumexp(pat, b["pat_ex"], H.shape[0])
        return -exl.mean(), exl.detach()

    def set_tokens(self, T: int) -> None:
        """Use a different token cap (no weight depends on it): for circuits larger than the training banks'."""
        self.T = int(T)
        self.O = 2 * (self.T + self.S)

    @torch.no_grad()
    def decode(self, b, samples: int = 0, temperature: float = 1.0, generator=None):
        """Greedy (samples=0) or ``samples`` sampled action sequences per example: (B, max(1,samples), S + 1)."""
        H = self.encode(b)
        B = H.shape[0]
        k = max(1, samples)
        ex = torch.arange(B, device=H.device).repeat_interleave(k)
        acts = torch.full((B * k, self.S + 1), -1, dtype=torch.long, device=H.device)
        done = torch.zeros(B * k, dtype=torch.bool, device=H.device)
        OO = self.O * self.O
        for t in range(self.S + 1):
            safe = torch.where((acts >= 0) & (acts < OO), acts, torch.zeros_like(acts))   # finished rows: dummy prefix
            lg = self.step_logits(H, b, ex, safe, t)
            if samples:
                p = torch.softmax(lg / temperature, -1)
                a = torch.multinomial(p, 1, generator=generator).squeeze(1)
            else:
                a = lg.argmax(-1)
            acts[:, t] = torch.where(done, acts[:, t], a)
            done |= a >= OO
            if done.all():
                break
        return acts.view(B, k, -1).cpu()


def segment_logsumexp(v, seg, n):
    m = torch.full((n,), NEG, device=v.device, dtype=v.dtype).scatter_reduce(0, seg, v.detach(), "amax",
                                                                             include_self=True)
    s = torch.zeros(n, device=v.device, dtype=v.dtype).index_add(0, seg, torch.exp(v - m[seg]))
    return torch.log(s.clamp_min(1e-30)) + m
