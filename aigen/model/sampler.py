"""Batched bottom-up circuit generation (E-base sampler).

Layer mode: at the start of each layer a width W_l is drawn from the size head; then
W_l gates are added one at a time (k = 1), each an unordered literal pair drawn from the
gate head restricted to legal pairs. Topo mode (E002): one gate per step, any existing
operands, no layers. After every gate the new node is simulated exactly; output j is
attached as soon as some node equals T_j (or its complement). Generation stops when all
outputs are attached, or fails ("truncated") at the depth cap L_cap / gate cap g_cap.

A *policy* maps (State, cols) -> (pair_logits (B,2N,2N), size_logits (B,W_max)).
``random_policy`` (uniform over legal choices) is the random-source control.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import torch

from .state import LAYER, TOPO, State, legal_pairs, literal_columns, pi_columns

Policy = Callable[[State, torch.Tensor], tuple]


def random_policy(w_max: int):
    def pol(st: State, cols: torch.Tensor):
        N = cols.shape[1]
        return (torch.zeros(st.B, 2 * N, 2 * N, device=cols.device),
                torch.zeros(st.B, w_max, device=cols.device))
    return pol


def model_policy(net, amp: bool = True):
    def pol(st: State, cols: torch.Tensor):
        with torch.autocast(cols.device.type, dtype=torch.bfloat16,
                            enabled=amp and cols.device.type == "cuda"):
            return net(st, cols)
    return pol


@dataclass
class Generated:
    gates: np.ndarray        # (B, G, 2) literals (AIGER numbering), only [:ngates] real
    ngates: np.ndarray       # (B,)
    outputs: np.ndarray      # (B, m) output literals (attached or closest-node fallback)
    attached: np.ndarray     # (B, m) bool, output found exactly during generation
    truncated: np.ndarray    # (B,) bool, hit L_cap / g_cap / no legal move
    layers_used: np.ndarray  # (B,)


def _sample(logits: torch.Tensor, temperature: float, greedy: torch.Tensor, gen) -> torch.Tensor:
    """Categorical sample per row (or argmax where greedy). logits already masked."""
    if temperature <= 0:
        return logits.argmax(-1)
    probs = torch.softmax(logits.float() / temperature, -1)
    s = torch.multinomial(probs, 1, generator=gen).squeeze(-1)
    return torch.where(greedy, logits.argmax(-1), s)


@torch.no_grad()
def generate(policy: Policy, tt: torch.Tensor, n: int, mode: str = LAYER, L_cap: int = 8,
             w_max: int = 8, g_cap: int = 64, temperature: float = 1.0,
             greedy: Optional[torch.Tensor] = None, generator: Optional[torch.Generator] = None) -> Generated:
    dev = tt.device
    B, m, R = tt.shape
    G = g_cap
    if greedy is None:
        greedy = torch.zeros(B, dtype=torch.bool, device=dev)
    ar = torch.arange(B, device=dev)
    gates = torch.zeros(B, G, 2, dtype=torch.long, device=dev)
    glayer = torch.zeros(B, G, dtype=torch.long, device=dev)
    gvalid = torch.zeros(B, G, dtype=torch.bool, device=dev)
    cols = torch.zeros(B, 1 + n + G, R, dtype=torch.bool, device=dev)
    cols[:, 1:1 + n] = pi_columns(n, dev)[None]
    ngates = torch.zeros(B, dtype=torch.long, device=dev)
    cur_layer = torch.full((B,), 1 if mode == LAYER else 0, dtype=torch.long, device=dev)
    cur_count = torch.zeros(B, dtype=torch.long, device=dev)
    width = torch.zeros(B, dtype=torch.long, device=dev)
    attached = torch.full((B, m), -1, dtype=torch.long, device=dev)
    truncated = torch.zeros(B, dtype=torch.bool, device=dev)

    def attach(rows: torch.Tensor, nodes: torch.Tensor):
        """Attach outputs whose target equals the column of `nodes` (or its complement)."""
        c = cols[rows, nodes]                                     # (k, R)
        t = tt[rows]                                              # (k, m, R)
        eq = (t == c[:, None]).all(-1)
        neq = (t == ~c[:, None]).all(-1)
        free = attached[rows] < 0
        lit = torch.where(eq, 2 * nodes[:, None], 2 * nodes[:, None] + 1)
        hit = free & (eq | neq)
        attached[rows] = torch.where(hit, lit, attached[rows])

    for v in range(1 + n):                                        # constant and PIs
        attach(ar, torch.full((B,), v, device=dev))
    done = (attached >= 0).all(1)

    for _ in range(G):
        act = torch.nonzero(~done).squeeze(1)
        if act.numel() == 0:
            break
        Gs = int(ngates[act].max().item()) + 1                    # live gate capacity
        st = State(n, gates[act, :Gs], glayer[act, :Gs], gvalid[act, :Gs], tt[act],
                   cur_layer[act], cur_count[act])
        sub_cols = cols[act, :1 + n + Gs]
        pair_logits, size_logits = policy(st, sub_cols)
        Nn = 1 + n + Gs
        if mode == LAYER:
            need = cur_count[act] == 0
            if need.any():
                sl = size_logits[:, :w_max].float()
                w = _sample(sl, temperature, greedy[act], generator) + 1
                width[act] = torch.where(need, w, width[act])
        legal = legal_pairs(st, mode)
        flat = pair_logits.float().reshape(len(act), -1).masked_fill(~legal.view(len(act), -1), float("-inf"))
        none = ~legal.view(len(act), -1).any(1)
        flat = flat.masked_fill(none[:, None], 0.0)               # avoid NaN; row is discarded
        choice = _sample(flat, temperature, greedy[act], generator)
        a, b = choice // (2 * Nn), choice % (2 * Nn)
        ok = ~none
        rows, a, b = act[ok], a[ok], b[ok]
        truncated[act[none]] = True
        done[act[none]] = True
        if rows.numel():
            k = ngates[rows]
            gates[rows, k, 0], gates[rows, k, 1] = a, b
            if mode == LAYER:
                glayer[rows, k] = cur_layer[rows]
            else:
                la = torch.where((a >> 1) > n, glayer[rows, ((a >> 1) - 1 - n).clamp(min=0)], 0)
                lb = torch.where((b >> 1) > n, glayer[rows, ((b >> 1) - 1 - n).clamp(min=0)], 0)
                glayer[rows, k] = 1 + torch.maximum(la, lb)
            gvalid[rows, k] = True
            lc = literal_columns(cols[rows])
            cols[rows, 1 + n + k] = lc[torch.arange(len(rows), device=dev), a] & lc[torch.arange(len(rows), device=dev), b]
            ngates[rows] += 1
            attach(rows, 1 + n + k)
            if mode == LAYER:
                cur_count[rows] += 1
                full = cur_count[rows] >= width[rows]
                cur_layer[rows] = torch.where(full, cur_layer[rows] + 1, cur_layer[rows])
                cur_count[rows] = torch.where(full, 0, cur_count[rows])
                over = full & (cur_layer[rows] > L_cap)
                truncated[rows[over]] = True
                done[rows[over]] = True
            else:
                cur_count[rows] = ngates[rows]
            cap = ngates[rows] >= G
            truncated[rows[cap]] = True
            done[rows[cap]] = True
            done |= (attached >= 0).all(1)
        truncated &= ~(attached >= 0).all(1)

    # fallback: closest existing node (either polarity) for unattached outputs
    outs = attached.clone()
    nv = torch.cat([torch.ones(B, 1 + n, dtype=torch.bool, device=dev), gvalid], 1)
    for j in range(m):
        miss = outs[:, j] < 0
        if miss.any():
            r = torch.nonzero(miss).squeeze(1)
            dist = (cols[r] != tt[r, j][:, None]).sum(-1)                 # (k, N)
            R_ = tt.shape[-1]
            lit_dist = torch.stack([dist, R_ - dist], -1).reshape(len(r), -1)
            lit_dist = lit_dist.masked_fill(~nv[r].repeat_interleave(2, 1), 10 ** 9)
            outs[r, j] = lit_dist.argmin(-1)
    lay_used = torch.where(gvalid, glayer, 0).max(1).values
    return Generated(gates.cpu().numpy(), ngates.cpu().numpy(), outs.cpu().numpy(),
                     (attached >= 0).cpu().numpy(), truncated.cpu().numpy(), lay_used.cpu().numpy())
