"""E-base network: plain transformer over node / target / global tokens.

Specification (docs/research_provenance.md §2.2): one token per existing node, built
from an MLP of its exact truth-table column (±1) plus type and layer embeddings; one
token per output target (MLP of T_j); one global token (n, m, current layer, gates
placed in this layer). No node or PI index embeddings and no edge features, so the
network is equivariant to permutations of the node tokens.

Heads:
* gate head: symmetric bilinear score over unordered literal pairs,
  s(a, b) = sym(e_a^T M e_b) with e_(u,p) = W_p h_u (a constant feature is appended to
  e so unary preferences are representable);
* size head: categorical over layer widths 1..W_max from the global token.

R1 (``phi="true"``) adds MLP(φ(a, b)) to every pair logit, where φ compares the exact
column of the candidate gate a AND b with each target T_j (coverage of T's on-set,
false-positive rate on T's off-set, size, Hamming distance, equality and implication
flags) plus a "computes a new function" flag. ``phi="ctrl"`` is the information-free control: identical features computed
against a fixed row-permutation of T (same on-set size, wrong rows).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn

from .state import State, simulate


PHI_PER_OUTPUT = 11
PHI_SHARED = 1          # "new function" flag


def phi_dim(m: int) -> int:
    return PHI_PER_OUTPUT * m + PHI_SHARED


_HASH_W = {}


def _hash_weights(R: int, device):
    key = (R, str(device))
    if key not in _HASH_W:
        g = torch.Generator().manual_seed(R)
        _HASH_W[key] = torch.randint(1, 1 << 15, (R, 2), generator=g).double().to(device)
    return _HASH_W[key]


def pair_features(lit_cols: torch.Tensor, tt: torch.Tensor, lit_valid: torch.Tensor = None) -> torch.Tensor:
    """φ for every literal pair. lit_cols (B, 2N, R) bool, tt (B, m, R) bool ->
    (B, 2N, 2N, 11*m [+1]) float. Uses |a∧b∧T| = (a⊙T)·b, so all pairs cost one matmul.

    Per output: on-set coverage, off-set false-positive rate, |c|/R, Hamming distance (and
    min with complement), c==T, c==!T, c<=T, T<=c, c<=!T, !T<=c. If ``lit_valid`` (B, 2N) is
    given, one shared flag is appended: the pair computes a *new* function, i.e. neither it
    nor its complement equals an existing node (exact via two 15-bit linear hashes in fp64).
    """
    L = lit_cols.float()
    R = L.shape[-1]
    cnt = L @ L.transpose(1, 2)                                   # |c|, c = a AND b
    feats = []
    for j in range(tt.shape[1]):
        t = tt[:, j].float()                                      # (B, R)
        tj = t.sum(-1)[:, None, None]
        on_on = (L * t[:, None, :]) @ L.transpose(1, 2)           # |c AND T|
        on_off = cnt - on_on                                      # |c AND !T|
        off_on = tj - on_on                                       # |!c AND T|
        off_off = R - cnt - off_on                                # |!c AND !T|
        ham = (on_off + off_on) / R
        z = lambda x: (x == 0).float()  # noqa: E731
        feats += [on_on / tj.clamp(min=1), on_off / (R - tj).clamp(min=1), cnt / R, ham, torch.minimum(ham, 1 - ham),
                  z(on_off) * z(off_on), z(on_on) * z(off_off),     # c == T, c == !T
                  z(on_off), z(off_on), z(on_on), z(off_off)]       # c<=T, T<=c, c<=!T, !T<=c
    if lit_valid is not None:
        B, P, _ = L.shape
        w = _hash_weights(R, L.device)                            # (R, 2)
        Ld = lit_cols.double()
        hp = torch.stack([(Ld * w[:, k]) @ Ld.transpose(1, 2) for k in range(2)], -1)   # (B, P, P, 2)
        hn = Ld @ w                                                # (B, P, 2) hashes of existing literals
        pk = (hp[..., 0] * (1 << 23) + hp[..., 1]).long().view(B, -1)
        nk = (hn[..., 0] * (1 << 23) + hn[..., 1]).long().masked_fill(~lit_valid, -1)
        nk, _ = nk.sort(-1)
        idx = torch.searchsorted(nk, pk).clamp(max=P - 1)
        member = nk.gather(1, idx) == pk                           # equals an existing literal
        feats.append((~member).float().view(B, P, P))
    return torch.stack(feats, -1)


@dataclass
class NetConfig:
    n: int
    m: int
    d: int = 256
    heads: int = 8
    layers: int = 6
    ff: int = 1024
    dropout: float = 0.0
    dk: int = 128
    max_layer: int = 32      # layer embedding size (>= L_cap + 2)
    w_max: int = 16          # size head classes
    max_count: int = 256     # gates-in-current-layer embedding size
    phi: str = "none"        # R1 lookahead pair features: "none" | "true" | "ctrl" (against a row-permuted T)
    phi_hidden: int = 64

    def to_dict(self):
        return asdict(self)


def mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Linear(h, o))


class EBaseNet(nn.Module):
    def __init__(self, cfg: NetConfig):
        super().__init__()
        self.cfg = cfg
        R, d = 1 << cfg.n, cfg.d
        self.col_mlp = mlp(R, d, d)
        self.tgt_mlp = mlp(R, d, d)
        self.type_emb = nn.Embedding(5, d)            # const, PI, gate, target, global
        self.layer_emb = nn.Embedding(cfg.max_layer, d)
        self.glob_layer = nn.Embedding(cfg.max_layer, d)
        self.glob_count = nn.Embedding(cfg.max_count, d)
        self.glob_n = nn.Embedding(16, d)
        self.glob_m = nn.Embedding(16, d)
        enc = nn.TransformerEncoderLayer(d, cfg.heads, cfg.ff, cfg.dropout, activation="gelu",
                                         batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc, cfg.layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.lit_proj = nn.Linear(d, 2 * cfg.dk)
        self.M = nn.Parameter(torch.eye(cfg.dk + 1) / (cfg.dk ** 0.5))
        self.size_head = mlp(d, d, cfg.w_max)
        if cfg.phi != "none":
            self.phi_mlp = mlp(phi_dim(cfg.m), cfg.phi_hidden, 1)
            g = torch.Generator().manual_seed(1234 + cfg.n)
            self.register_buffer("ctrl_perm", torch.randperm(1 << cfg.n, generator=g), persistent=False)

    def forward(self, st: State, cols: torch.Tensor = None):
        """Returns (pair_logits (B, 2N, 2N) symmetric, unmasked; size_logits (B, W_max))."""
        if cols is None:
            cols = simulate(st)
        B, N, _ = cols.shape
        cfg = self.cfg
        x_nodes = (self.col_mlp(cols.float() * 2 - 1) + self.type_emb(st.node_type())
                   + self.layer_emb(st.node_layer().clamp(max=cfg.max_layer - 1)))
        x_tgt = self.tgt_mlp(st.tt.float() * 2 - 1) + self.type_emb.weight[3]
        g = (self.type_emb.weight[4] + self.glob_layer(st.cur_layer.clamp(max=cfg.max_layer - 1))
             + self.glob_count(st.cur_count.clamp(max=cfg.max_count - 1))
             + self.glob_n.weight[min(st.n, 15)] + self.glob_m.weight[min(st.tt.shape[1], 15)])
        x = torch.cat([x_nodes, x_tgt, g[:, None]], 1)
        pad = torch.cat([~st.node_valid(),
                         torch.zeros(B, st.tt.shape[1] + 1, dtype=torch.bool, device=x.device)], 1)
        h = self.norm(self.encoder(x, src_key_padding_mask=pad))
        hn = h[:, :N]
        e = self.lit_proj(hn).view(B, N, 2, cfg.dk).reshape(B, 2 * N, cfg.dk)
        e = torch.cat([e, torch.ones_like(e[..., :1])], -1).float()
        s = e @ self.M.float() @ e.transpose(1, 2)
        s = 0.5 * (s + s.transpose(1, 2))
        if cfg.phi != "none":
            tt = st.tt if cfg.phi == "true" else st.tt[..., self.ctrl_perm]
            lit = torch.stack([cols, ~cols], 2).reshape(B, 2 * N, -1)
            with torch.autocast(x.device.type, enabled=False):
                lv = st.node_valid().repeat_interleave(2, 1)
                s = s + self.phi_mlp(pair_features(lit, tt, lv)).squeeze(-1)
        size_logits = self.size_head(h[:, -1]).float()
        return s, size_logits


def build_net(cfg: NetConfig) -> EBaseNet:
    return EBaseNet(cfg)
