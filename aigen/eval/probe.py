"""Last-gate completion probe (research_provenance §3, rung R1 criterion).

For each single-output table, reveal the whole ASAP-sorted reference *except the gate
that drives the output* (the only gate in the top layer of a pruned reference) and ask
the policy for one gate. The pick is correct if the AND of the chosen pair equals T or
!T. Any functionally correct pair counts, not only the reference one. This isolates
"can the model recognise a good gate when the answer is one step away" from "can it
plan a long sequence without compounding errors".

Reported per cohort:
  top1      argmax over legal pairs is functionally correct
  top5      some correct pair among the 5 highest-scoring legal pairs
  ref_hit   argmax is exactly the reference pair
  chance    fraction of legal pairs that are correct (what a uniform policy gets)
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import torch

from ..model.net import pair_features
from ..model.state import LAYER, State, legal_pairs, literal_columns, pair_index, simulate
from ..model.train_data import RefSet, collate


def _probe_example(rs: RefSet, i: int, mode: str):
    G = int(rs.num_gates[i])
    gates, lay = rs.gates[i, :G], rs.layer[i, :G]
    out = int(rs.outs[i, 0]) >> 1
    k = out - 1 - rs.n
    if rs.m != 1 or k < 0 or (mode == LAYER and int((lay == lay[k]).sum()) != 1):
        return None
    valid = np.ones(G, dtype=bool)
    valid[k] = False
    return dict(gates=gates, layer=lay, valid=valid, tt=rs.tt[i],
                cur_layer=int(lay[k]) if mode == LAYER else 0,
                cur_count=0 if mode == LAYER else G - 1, tgt=gates[k], rem=gates[k:k + 1],
                width=1, size_on=False)


@torch.no_grad()
def last_gate_probe(policy, rs: RefSet, mode: str, device, batch: int = 64) -> Dict[str, float]:
    ex = [e for e in (_probe_example(rs, i, mode) for i in range(len(rs))) if e is not None]
    res = {"top1": [], "top5": [], "ref_hit": [], "chance": []}
    for s in range(0, len(ex), batch):
        b = collate(ex[s:s + batch], rs.n)
        st = State(rs.n, b["gates"].to(device), b["gate_layer"].to(device), b["gate_valid"].to(device),
                   b["tt"].to(device), b["cur_layer"].to(device), b["cur_count"].to(device))
        cols = simulate(st)
        logits, _ = policy(st, cols)
        legal = legal_pairs(st, mode)
        B, N = st.B, st.N
        phi = pair_features(literal_columns(cols), st.tt[:, :1])
        correct = ((phi[..., 5] + phi[..., 6]) > 0) & legal
        flat = logits.float().reshape(B, -1).masked_fill(~legal.view(B, -1), float("-inf"))
        top = flat.topk(5, -1).indices
        cflat = correct.view(B, -1)
        res["top1"] += cflat.gather(1, top[:, :1]).squeeze(1).float().tolist()
        res["top5"] += cflat.gather(1, top).any(1).float().tolist()
        t = b["tgt"].to(device)
        res["ref_hit"] += (top[:, 0] == pair_index(t[:, 0], t[:, 1], N)).float().tolist()
        res["chance"] += (cflat.sum(1) / legal.view(B, -1).sum(1).clamp(min=1)).float().tolist()
    out = {k: float(np.mean(v)) if v else float("nan") for k, v in res.items()}
    out["tables"] = len(ex)
    return out
