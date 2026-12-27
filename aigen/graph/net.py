"""Two-stream graph transformer for the whole-graph generator.

A node stream (one token per constant / input / cell / output) and a node-pair stream
(one feature vector per ordered pair i -> j), in the style of DiGress / DIRECTO: attention
between nodes is biased by the pair features, the pair features are updated from both
endpoints and the attention scores, and a global vector carries the flow time, the depth
budget and the target and modulates both streams (FiLM). There are no node-index
embeddings, so permuting the cells of a layer permutes every output the same way.

Wire choices are read from the final pair features: for cell i, slot s and polarity p,
logit(i.s -> j.p) = head(e_ij); a NULL ("unused cell") logit comes from the cell token.

Feedback (self-conditioning, ``GraphNetConfig.feedback``): the network can also see its own
previous best guess of the finished circuit. Every kind includes the guess's wiring; on top:
* ``wiring``  nothing else (the control: seeing the guess without executing it);
* ``output``  the guess's simulated output, its error against the target, the error rate;
* ``nodes``   as ``output``, plus the simulated truth table of every signal of the guess;
* ``diagnosis`` as ``nodes``, plus per cell: the rows where complementing it changes the output,
  the value it must take there, how many wrong and right rows that flip would touch, and
  whether changing it alone can repair the circuit;
* ``gains``   as ``diagnosis``, plus per wire and candidate source (in the pair stream): how many
  wrong rows that single rewire would remove, and whether it would make the circuit exact.

``liveness_input`` (E081) replaces the cell flag "used" (exists with two wires, which every cell of the
every-cell grid is) by "in the structural fan-in cone of an output", on the state and on the feedback guess.
It reuses the existing embedding entries, so it adds no parameters.
The channels end in zero-initialised layers, so a new network behaves as if it had no
feedback, and a learned null vector marks "no feedback" (dropped, or the first step).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import directo_layers
from .grid import NUM_EDGE_CLASSES, GridSpec, diagnose, edge_classes, output_cone, rewire_gains, simulate


@dataclass
class GraphNetConfig:
    n: int
    m: int
    L: int
    W: int
    d: int = 256
    de: int = 64
    dy: int = 64
    heads: int = 8
    layers: int = 6
    ff: int = 512
    ff_e: int = 128
    dropout: float = 0.1
    feedback: str = "none"                 # none / wiring / output / nodes / diagnosis / gains
    rank_emb: bool = False                 # label each cell with its position in the layer (sorted placement)
    two_way: bool = False                  # second attention stream: nodes also hear from their readers
    block: str = "ours"                    # ours / directo (the teammate's whole attention block)
    liveness_input: bool = False           # E081: the "used" flags mean "in the output's cone", not "exists"

    def to_dict(self):
        d = asdict(self)
        if not d["liveness_input"]:            # absent when off, so older checkpoints' configs still compare equal
            del d["liveness_input"]
        return d


def mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Linear(h, o))


def time_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    f = torch.exp(-math.log(1000.0) * torch.arange(half, device=t.device) / half)
    a = t.float()[:, None] * 1000.0 * f[None]
    return torch.cat([a.sin(), a.cos()], 1)


class Block(nn.Module):
    def __init__(self, c: GraphNetConfig):
        super().__init__()
        d, de, dy, H = c.d, c.de, c.dy, c.heads
        self.H, self.dh = H, d // H
        self.qkv = nn.Linear(d, 3 * d)
        self.bias = nn.Linear(de, H)
        self.o = nn.Linear(d, d)
        self.e2n = nn.Linear(de, d)
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ffn = mlp(d, c.ff, d)
        self.src, self.dst, self.sc = nn.Linear(d, de), nn.Linear(d, de), nn.Linear(H, de)
        self.lne1, self.lne2 = nn.LayerNorm(de), nn.LayerNorm(de)
        self.ffn_e = mlp(de, c.ff_e, de)
        self.film_h, self.film_e = nn.Linear(dy, 2 * d), nn.Linear(dy, 2 * de)
        self.glob = mlp(dy + d + de, 2 * dy, dy)
        self.lny = nn.LayerNorm(dy)
        self.drop = nn.Dropout(c.dropout)

    def forward(self, h, e, y, node_on, pair_on, rev=None):
        B, N, d = h.shape
        q, k, v = self.qkv(h).view(B, N, 3, self.H, self.dh).unbind(2)
        s = torch.einsum("bihd,bjhd->bijh", q, k) / math.sqrt(self.dh) + self.bias(e)  # (B,N,N,H)
        att = s.masked_fill(~pair_on[..., None], float("-inf")).softmax(2)
        att = torch.nan_to_num(att)                                  # rows of absent nodes
        hn = torch.einsum("bijh,bjhd->bihd", att, v).reshape(B, N, d)
        pw = pair_on[..., None].to(e.dtype)
        e_mean = (e * pw).sum(2) / pw.sum(2).clamp(min=1)
        g_h, b_h = self.film_h(y).chunk(2, -1)
        h_new = h + self.drop(self.o(hn)) + self.e2n(e_mean)
        if rev is not None:
            h_new = h_new + self.drop(rev(h, e, pair_on))
        h_new = self.ln1(h_new)
        h_new = h_new * (1 + g_h[:, None]) + b_h[:, None]
        h_new = self.ln2(h_new + self.drop(self.ffn(h_new)))
        g_e, b_e = self.film_e(y).chunk(2, -1)
        e_new = self.lne1(e + self.src(h)[:, :, None] + self.dst(h)[:, None, :] + self.sc(s))
        e_new = e_new * (1 + g_e[:, None, None]) + b_e[:, None, None]
        e_new = self.lne2(e_new + self.drop(self.ffn_e(e_new)))
        nw = node_on[..., None].to(h.dtype)
        h_mean = (h_new * nw).sum(1) / nw.sum(1).clamp(min=1)
        e_all = (e_new * pw).sum((1, 2)) / pw.sum((1, 2)).clamp(min=1)
        y = self.lny(y + self.glob(torch.cat([y, h_mean, e_all], -1)))
        return h_new, e_new, y


class ReverseAttention(nn.Module):
    """Two-way attention, direction only: node i attends to node j with the pair features of
    j -> i, so a gate can hear from the gates that read it. The pair update stays one-way, as in
    the teammate's block. The last layer starts at zero, so a new network matches the one-way one."""

    def __init__(self, c: GraphNetConfig):
        super().__init__()
        self.H, self.dh = c.heads, c.d // c.heads
        self.qkv = nn.Linear(c.d, 3 * c.d)
        self.bias = nn.Linear(c.de, c.heads)
        self.o = nn.Linear(c.d, c.d)
        nn.init.zeros_(self.o.weight)
        nn.init.zeros_(self.o.bias)

    def forward(self, h, e, pair_on):
        B, N, d = h.shape
        q, k, v = self.qkv(h).view(B, N, 3, self.H, self.dh).unbind(2)
        s = torch.einsum("bihd,bjhd->bijh", q, k) / math.sqrt(self.dh) + self.bias(e.transpose(1, 2))
        att = torch.nan_to_num(s.masked_fill(~pair_on[..., None], float("-inf")).softmax(2))
        return self.o(torch.einsum("bijh,bjhd->bihd", att, v).reshape(B, N, d))


class DirectoBlock(nn.Module):
    """The teammate's whole attention block (vendored DIRECTO, two-way), behind our block's interface."""

    def __init__(self, c: GraphNetConfig):
        super().__init__()
        directo_layers.CHECK_MASKS = False             # its check forces a GPU sync twice per layer
        self.layer = directo_layers.XEyTransformerLayer(dx=c.d, de=c.de, dy=c.dy, n_head=c.heads, dim_ffX=c.ff,
                                                        dim_ffE=c.ff_e, dim_ffy=2 * c.dy, dropout=c.dropout, dual=True)

    def forward(self, h, e, y, node_on, pair_on, rev=None):
        return self.layer(h, e, y, node_on.to(h.dtype))


class GraphNet(nn.Module):
    def __init__(self, c: GraphNetConfig):
        super().__init__()
        self.cfg = c
        # Feedback channels switched off at sampling, to measure dependence on a trained model. Not part
        # of the checkpoint. "gains", "diagnosis", "nodes", "output" remove that channel; "all" gives the
        # learned no-feedback vectors at every step.
        self.fb_off = frozenset()
        d, de, dy = c.d, c.de, c.dy
        R = 1 << c.n
        self.type_emb = nn.Embedding(4, d)
        self.layer_emb = nn.Embedding(c.L + 2, d)
        self.flag_emb = nn.Embedding(4, d)                 # (exists, used)
        self.col = nn.Linear(R, d)
        self.tgt = nn.Linear(R, d)
        self.mis = nn.Linear(R, d)
        self.edge_emb = nn.Embedding(NUM_EDGE_CLASSES, de)
        self.rel_emb = nn.Embedding(2 * c.L + 5, de)       # layer(i) - layer(j)
        self.y_time = mlp(64, dy, dy)
        self.y_budget = nn.Embedding(c.L + 1, dy)
        self.y_tgt = nn.Linear(R, dy)
        self.blocks = nn.ModuleList((DirectoBlock if c.block == "directo" else Block)(c) for _ in range(c.layers))
        self.ptr = mlp(de, de, 4)                          # (slot a, slot b) x (direct, inverted)
        self.ptr_out = mlp(de, de, 2)
        self.null = nn.Linear(d, 2)
        if c.feedback != "none":                           # same modules for every kind: same init
            self.fb_edge = nn.Embedding(NUM_EDGE_CLASSES, de)
            self.fb_used = nn.Embedding(3, d)              # not a cell / unused / used
            self.fb_col, self.fb_out, self.fb_err = nn.Linear(R, d), nn.Linear(R, d), nn.Linear(R, d)
            self.fb_rate = nn.Linear(1, dy)
            self.fb_h, self.fb_e, self.fb_y = nn.Linear(d, d), nn.Linear(de, de), nn.Linear(dy, dy)
            for lin in (self.fb_h, self.fb_e, self.fb_y):
                nn.init.zeros_(lin.weight)
                nn.init.zeros_(lin.bias)
            self.null_h = nn.Parameter(torch.zeros(d))
            self.null_e = nn.Parameter(torch.zeros(de))
            self.null_y = nn.Parameter(torch.zeros(dy))
        if c.feedback in ("diagnosis", "gains"):           # built last: the rest starts as in ``nodes``
            self.fb_obs, self.fb_req, self.fb_count = nn.Linear(R, d), nn.Linear(R, d), nn.Linear(3, d)
        if c.feedback == "gains":                          # built last: the rest starts as in ``diagnosis``
            self.fb_gain = nn.Linear(8, de)
        if c.two_way:                                      # built last: the rest keeps its initial weights
            self.rev = nn.ModuleList(ReverseAttention(c) for _ in range(c.layers))
        if c.rank_emb:
            self.rank = nn.Embedding(c.W, d)

    def feedback_terms(self, spec: GridSpec, guess, cell_on, tt):
        """Node, pair and global feedback channels from the guess's exact simulation."""
        g = spec.grid
        B, n, m = guess.shape[0], g.n, g.m
        sgn = lambda b: b.float() * 2 - 1                  # noqa: E731
        cols, outs, used = simulate(spec, guess, cell_on)
        if self.cfg.liveness_input:                        # E081: the guess's output cone
            used = output_cone(spec, guess) & cell_on.reshape(B, -1)
        dev = guess.device
        zero = lambda k: torch.zeros(B, k, dtype=torch.long, device=dev)  # noqa: E731
        h = self.fb_used(torch.cat([zero(1 + n), used.long() + 1, zero(m)], 1))
        y = torch.zeros(B, self.cfg.dy, device=dev, dtype=h.dtype)
        if self.cfg.feedback in ("output", "nodes", "diagnosis", "gains") and "output" not in self.fb_off:
            err = outs ^ tt
            pad = torch.zeros(B, g.num_src, h.shape[-1], device=dev, dtype=h.dtype)
            h = h + torch.cat([pad, self.fb_out(sgn(outs)) + self.fb_err(sgn(err))], 1)
            y = self.fb_rate(err.float().mean((1, 2))[:, None])
        if self.cfg.feedback in ("nodes", "diagnosis", "gains") and "nodes" not in self.fb_off:
            pad = torch.zeros(B, m, h.shape[-1], device=dev, dtype=h.dtype)
            h = h + torch.cat([self.fb_col(sgn(cols)), pad], 1)
        if self.cfg.feedback in ("diagnosis", "gains") and "diagnosis" not in self.fb_off:
            dg = diagnose(spec, guess, cell_on, tt)
            R = cols.shape[-1]
            counts = torch.stack([dg["fix"].sum(2) / R, dg["brk"].sum(2) / R, dg["rect"].float()], 2)
            # required value: +1 / -1 on rows that matter, 0 on rows the output ignores
            cell = (self.fb_obs(sgn(dg["obs"])) + self.fb_req(sgn(dg["req"]) * dg["obs"].float())
                    + self.fb_count(counts.to(h.dtype)))
            h = h + torch.cat([torch.zeros(B, 1 + n, h.shape[-1], device=dev, dtype=h.dtype), cell,
                               torch.zeros(B, m, h.shape[-1], device=dev, dtype=h.dtype)], 1)
        e = self.fb_edge(edge_classes(spec, guess))
        if self.cfg.feedback == "gains" and "gains" not in self.fb_off:
            e = e + self.fb_gain(self.gain_channels(spec, guess, cell_on, tt).to(e.dtype))
        return self.fb_h(h), self.fb_e(e), self.fb_y(y)

    @staticmethod
    def gain_channels(spec: GridSpec, guess, cell_on, tt):
        """(B, N, N, 8) for pair (wire owner i, source j): (share of rows gained, makes the circuit
        exact), for (slot a, slot b) x (direct, inverted). Outputs have one slot; the rest is 0."""
        g = spec.grid
        B, n, S, m, LW = guess.shape[0], g.n, g.num_src, g.m, g.L * g.W
        gains, wrong = rewire_gains(spec, guess, cell_on, tt)
        solves = (gains == wrong[:, None, None]) & (wrong > 0)[:, None, None]
        ch = torch.stack([gains.float() / tt.shape[-1], solves.float()], 3)   # (B, V, 2S, 2)
        out = torch.zeros(B, g.num_nodes, g.num_nodes, 8, device=guess.device)
        out[:, 1 + n:S, :S] = ch[:, :2 * LW].view(B, LW, 2, S, 2, 2).permute(0, 1, 3, 2, 4, 5).flatten(3)
        out[:, S:, :S, :4] = ch[:, 2 * LW:].view(B, m, S, 2, 2).flatten(3)
        return out

    def forward(self, spec: GridSpec, x, cell_on, tt, t, budget, guess=None, fb_on=None):
        """x (B, V) current candidates, cell_on (B, L, W), tt (B, m, R) bool target,
        t (B,) flow time, budget (B,) depth budget -> logits (B, V, C) (unmasked).
        ``guess`` (B, V) is the previous best guess; ``fb_on`` (B,) says which examples use
        it (default all). Examples without feedback get the null vectors."""
        g = spec.grid
        B = x.shape[0]
        n, S, m, LW = g.n, g.num_src, g.m, g.L * g.W
        cols, outs, used = simulate(spec, x, cell_on)
        sgn = lambda b: b.float() * 2 - 1                  # noqa: E731
        on = cell_on.reshape(B, LW)
        if self.cfg.liveness_input:                        # E081: in every-cell mode ``used`` equals ``exists``
            used = output_cone(spec, x) & on
        dev = x.device
        exists = torch.cat([torch.ones(B, 1 + n, dtype=torch.bool, device=dev), on,
                            torch.ones(B, m, dtype=torch.bool, device=dev)], 1)
        usedf = torch.cat([torch.ones(B, 1 + n, dtype=torch.bool, device=dev), used,
                           torch.ones(B, m, dtype=torch.bool, device=dev)], 1)
        h = (self.type_emb(spec.node_type)[None] + self.layer_emb(spec.node_layer)[None]
             + self.flag_emb(exists.long() * 2 + usedf.long()))
        h = h + torch.cat([self.col(sgn(cols)), self.col(sgn(outs)) + self.tgt(sgn(tt))
                           + self.mis(sgn(outs ^ tt))], 1)
        if self.cfg.rank_emb:                              # breaks cell-order equivariance on purpose
            lab = self.rank(torch.arange(g.W, device=dev).repeat(g.L))
            h = h + torch.cat([torch.zeros(1 + n, h.shape[-1], device=dev, dtype=h.dtype), lab,
                               torch.zeros(m, h.shape[-1], device=dev, dtype=h.dtype)], 0)[None]
        rel = (spec.node_layer[:, None] - spec.node_layer[None, :]).clamp(-g.L - 2, g.L + 2) + g.L + 2
        e = self.edge_emb(edge_classes(spec, x)) + self.rel_emb(rel)[None]
        y = self.y_time(time_embedding(t, 64)) + self.y_budget(budget) + self.y_tgt(sgn(tt)).mean(1)
        if self.cfg.feedback != "none":
            if guess is None or "all" in self.fb_off:
                h, e, y = h + self.null_h, e + self.null_e, y + self.null_y
            else:
                use = torch.ones(B, dtype=torch.bool, device=dev) if fb_on is None else fb_on
                fh, fe, fy = self.feedback_terms(spec, guess, cell_on, tt)
                h = h + torch.where(use[:, None, None], fh, self.null_h)
                e = e + torch.where(use[:, None, None, None], fe, self.null_e)
                y = y + torch.where(use[:, None], fy, self.null_y)
        pair_on = exists[:, :, None] & exists[:, None, :]
        for i, blk in enumerate(self.blocks):
            h, e, y = blk(h, e, y, exists, pair_on, rev=self.rev[i] if self.cfg.two_way else None)
        P = self.ptr(e[:, 1 + n:S, :S]).float()                               # (B, LW, S, 4)
        P = P.view(B, LW, S, 2, 2).permute(0, 1, 3, 2, 4).reshape(B, 2 * LW, 2 * S)
        nl = self.null(h[:, 1 + n:S]).float().reshape(B, 2 * LW, 1)
        Po = self.ptr_out(e[:, S:, :S]).float().reshape(B, m, 2 * S)
        gate = torch.cat([P, nl], 2)
        out = torch.cat([Po, torch.zeros(B, m, 1, device=dev)], 2)
        return torch.cat([gate, out], 1)
