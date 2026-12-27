"""Interrupt-safe training loop for E-base.

* Fixed number of optimizer steps (not wall time).
* Checkpoints are written atomically (tmp file + rename) every ``ckpt_every`` steps and
  whenever SIGTERM / SIGUSR1 / SIGINT arrives (Slurm pre-emption, time limit, Ctrl-C).
  After such a signal the loop raises :class:`Interrupted`; re-running resumes from
  ``last.pt``. A finished run writes ``final.pt`` and is never retrained.
* Logs JSON lines to ``train_log.jsonl``.
"""
from __future__ import annotations

import json
import math
import os
import signal
import time
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

from .net import EBaseNet, NetConfig
from .state import legal_pairs, pair_index, simulate
from .train_data import RefSet, TeacherForcing, batch_to_state


class Interrupted(RuntimeError):
    pass


_STOP = {"flag": False, "sig": None}


def install_signal_handlers():
    def h(sig, frame):
        _STOP["flag"], _STOP["sig"] = True, sig
    for s in (signal.SIGTERM, signal.SIGINT, getattr(signal, "SIGUSR1", None)):
        if s is not None:
            signal.signal(s, h)


def stop_requested() -> bool:
    return _STOP["flag"]


def atomic_save(obj, path: str):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def data_meta(rs: RefSet) -> dict:
    """Generation limits derived from the training references (stored in checkpoints)."""
    return {"n": rs.n, "m": rs.m, "L_cap": int(rs.depth.max()) + 2, "w_max": rs.max_width(),
            "g_cap": max(8, 2 * int(rs.num_gates.max()))}


def gate_loss(net: EBaseNet, batch, n: int, mode: str, device, check_legal: bool = False):
    st = batch_to_state(batch, n, device)
    cols = simulate(st)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        pair_logits, size_logits = net(st, cols)
    legal = legal_pairs(st, mode)
    B, N = st.B, st.N
    flat = pair_logits.float().reshape(B, -1).masked_fill(~legal.view(B, -1), float("-inf"))
    tgt = batch["tgt"].to(device)
    ti = pair_index(tgt[:, 0], tgt[:, 1], N)
    if check_legal:
        bad = ~legal.view(B, -1).gather(1, ti[:, None]).squeeze(1)
        if bad.any():
            raise AssertionError(f"{int(bad.sum())} reference targets are illegal under the mask")
    ce = F.cross_entropy(flat, ti, reduction="none")
    size_on = batch["size_on"].to(device)
    width = batch["width"].to(device)
    ce_size = torch.zeros_like(ce)
    if size_on.any():
        w_max = size_logits.shape[1]
        ce_size[size_on] = F.cross_entropy(size_logits[size_on].float(),
                                           (width[size_on] - 1).clamp(max=w_max - 1), reduction="none")
    loss = (ce + ce_size).mean()
    with torch.no_grad():
        acc = (flat.argmax(-1) == ti).float().mean().item()
        rem = batch["rem"].to(device)
        rvalid = rem[..., 0] >= 0
        ri = pair_index(rem[..., 0].clamp(min=0), rem[..., 1].clamp(min=0), N)
        nrem = rvalid.sum(1).clamp(min=1).float()
        set_acc = ((ri == flat.argmax(-1)[:, None]) & rvalid).any(1).float().mean().item()
        ce_floor = torch.log(nrem).mean().item()
        sacc = ((size_logits.argmax(-1) + 1 == width)[size_on].float().mean().item()
                if size_on.any() else float("nan"))
    return loss, {"loss": loss.item(), "gate_ce": ce.mean().item(), "gate_acc": acc,
                  "gate_acc_ceiling": (1.0 / nrem).mean().item(), "gate_set_acc": set_acc,
                  "gate_ce_floor": ce_floor, "gate_ce_excess": ce.mean().item() - ce_floor,
                  "size_ce": ce_size[size_on].mean().item() if size_on.any() else float("nan"),
                  "size_acc": sacc}


def lr_at(step: int, cfg: dict) -> float:
    w, T = cfg.get("warmup", 1000), cfg["steps"]
    if step < w:
        return cfg["lr"] * (step + 1) / w
    p = (step - w) / max(1, T - w)
    return cfg["lr"] * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, p))))


def build_from_ckpt(ck: dict, device) -> EBaseNet:
    net = EBaseNet(NetConfig(**ck["net_cfg"])).to(device)
    net.load_state_dict(ck["model"])
    return net.eval()


def train(cfg: dict, rs: RefSet, out_dir: str, device: Optional[torch.device] = None,
          eval_fn=None, log=print) -> str:
    """Train (or resume) and return the path of ``final.pt``.

    ``cfg`` keys: mode, steps, batch_size, lr, warmup, weight_decay, grad_clip, seed,
    augment, ckpt_every, log_every, num_workers, net (dict of NetConfig overrides),
    and optionally eval_every + early_stop (used by the overfit gate with ``eval_fn``).
    """
    os.makedirs(out_dir, exist_ok=True)
    final, last = os.path.join(out_dir, "final.pt"), os.path.join(out_dir, "last.pt")
    if os.path.exists(final):
        log(f"[train] {final} exists; skipping")
        return final
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg["seed"])
    meta = data_meta(rs)
    meta.update({k: cfg[k] for k in ("L_cap", "w_max", "g_cap") if k in cfg})
    net_cfg = NetConfig(n=rs.n, m=rs.m, w_max=meta["w_max"], max_layer=meta["L_cap"] + 2,
                        **cfg.get("net", {}))
    net = EBaseNet(net_cfg).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg.get("weight_decay", 0.01),
                            betas=(0.9, 0.98))
    step, history = 0, []
    if os.path.exists(last):
        ck = torch.load(last, map_location=device, weights_only=False)
        net.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step, history = ck["step"], ck.get("history", [])
        log(f"[train] resumed from step {step}")
    n_params = sum(p.numel() for p in net.parameters())
    log(f"[train] {n_params / 1e6:.2f}M params, meta={meta}, device={device}")

    def ckpt(path):
        atomic_save({"model": net.state_dict(), "opt": opt.state_dict(), "step": step, "cfg": cfg,
                     "net_cfg": net_cfg.to_dict(), "meta": meta, "history": history}, path)

    ds = TeacherForcing(rs, cfg["batch_size"], cfg["mode"], cfg.get("augment", True), cfg["seed"], step)
    nw = cfg.get("num_workers", 0)
    loader = torch.utils.data.DataLoader(ds, batch_size=None, num_workers=nw,
                                         persistent_workers=False, prefetch_factor=4 if nw else None)
    it = iter(loader)
    install_signal_handlers()
    t0, agg = time.time(), []
    logf = open(os.path.join(out_dir, "train_log.jsonl"), "a")
    try:
        while step < cfg["steps"]:
            batch = next(it)
            for g in opt.param_groups:
                g["lr"] = lr_at(step, cfg)
            net.train()
            loss, info = gate_loss(net, batch, rs.n, cfg["mode"], device, check_legal=step < 50)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(net.parameters(), cfg.get("grad_clip", 1.0))
            opt.step()
            step += 1
            info["grad_norm"] = float(gn)
            agg.append(info)
            if step % cfg.get("log_every", 100) == 0 or step == cfg["steps"]:
                rec = {k: float(np.nanmean([a[k] for a in agg])) for k in agg[0]}
                rec.update(step=step, lr=lr_at(step - 1, cfg), sec=round(time.time() - t0, 1))
                history.append(rec)
                logf.write(json.dumps(rec) + "\n")
                logf.flush()
                log(f"[train] {rec}")
                agg = []
            if eval_fn is not None and cfg.get("eval_every") and step % cfg["eval_every"] == 0:
                net.eval()
                res = eval_fn(net, meta, step)
                history.append({"step": step, "eval": res})
                logf.write(json.dumps({"step": step, "eval": res}) + "\n")
                logf.flush()
                if cfg.get("early_stop") and res.get("stop"):
                    log(f"[train] early stop at step {step}: {res}")
                    break
            if step % cfg.get("ckpt_every", 1000) == 0:
                ckpt(last)
            if stop_requested():
                ckpt(last)
                raise Interrupted(f"signal {_STOP['sig']} at step {step}; checkpoint saved")
    finally:
        logf.close()
    ckpt(final)
    if os.path.exists(last):
        os.remove(last)
    return final
