"""Training and evaluation of the patch model (E062, E063).

Sampling (matched across arms, docs/patch_construction/README.md §2): draw a training function uniformly,
then one of its parent realizations uniformly (only the stored reference in one-realization arms), then a
hole size uniformly among the arm's sizes that parent has, then a hole uniformly. Batch ``step`` is a
function of (seed, step) only, so a resumed run sees the same stream.
"""
from __future__ import annotations

import json
import os
import time
from typing import Dict, List, Optional

import numpy as np
import torch

from ..model.train import Interrupted, atomic_save, install_signal_handlers, lr_at, stop_requested
from .bank import add_decoys, hole_decoys, parent_aig
from .holes import MAX_GATES, NEW, canonical, make_hole, verify
from .model import PatchNet, PatchNetConfig, actions_to_patch, collate, feature_dim, featurize, patch_actions


def hole_obj(bank, i: int, n: int, D: int):
    pid = int(bank["h_parent"][i])
    w = tuple(int(x) for x in bank["h_window"][i] if x >= 0)
    aig = parent_aig(bank, pid, n)
    dec = hole_decoys(bank, i)
    return make_hole(add_decoys(aig, dec) if dec else aig, int(bank["p_tt"][pid]), w, D)


def stored_patches(bank, i: int):
    out = []
    for j in range(int(bank["h_np"][i])):
        gates = tuple((int(a), int(b)) for a, b in bank["h_pg"][i, j] if a >= 0)
        out.append((gates, int(bank["h_pr"][i, j])))
    return out


class Sampler:
    def __init__(self, bank, sizes, parents: str):
        self.by_func: Dict[int, Dict[int, Dict[int, np.ndarray]]] = {}
        sel = np.isin(bank["h_size"], sizes)
        if parents == "stored":
            sel &= bank["p_real"][bank["h_parent"]] == 0
        elif parents != "multi":
            raise ValueError(parents)
        idx = np.flatnonzero(sel)
        tmp: Dict[int, Dict[int, Dict[int, list]]] = {}
        for i in idx:
            pid = int(bank["h_parent"][i])
            tmp.setdefault(int(bank["p_row"][pid]), {}).setdefault(pid, {}).setdefault(int(bank["h_size"][i]), []).append(i)
        self.funcs = np.array(sorted(tmp))
        self.tree = {f: [(pid, {s: np.array(v) for s, v in d.items()}) for pid, d in sorted(ps.items())]
                     for f, ps in tmp.items()}
        self.n_holes = int(len(idx))

    def draw(self, rng) -> int:
        f = int(self.funcs[rng.integers(len(self.funcs))])
        ps = self.tree[f]
        pid, sizes = ps[rng.integers(len(ps))]
        ks = sorted(sizes)
        hs = sizes[ks[rng.integers(len(ks))]]
        return int(hs[rng.integers(len(hs))])


class PatchBatches(torch.utils.data.IterableDataset):
    def __init__(self, bank, cfg: dict, T: int, start_step: int):
        self.bank, self.cfg, self.T, self.start = bank, cfg, T, start_step
        self.n, self.D = int(bank["meta"]["n"]), int(bank["meta"]["depth_limit"])
        self.sampler = Sampler(bank, cfg["sizes"], cfg["parents"])

    def batch(self, step: int):
        rng = np.random.default_rng([int(self.cfg["seed"]), int(step)])
        idx = [self.sampler.draw(rng) for _ in range(self.cfg["batch_size"])]
        holes = [hole_obj(self.bank, i, self.n, self.D) for i in idx]
        specs = [(h.care, h.req) for h in holes]
        if self.cfg.get("spec") == "shuffled":
            perm = rng.permutation(len(holes))
            specs = [specs[p] for p in perm]
        exs, tg = [], []
        for i, h, (c, r) in zip(idx, holes, specs):
            e = featurize(h, self.T, c, r)
            pats = stored_patches(self.bank, i)
            if self.cfg["loss"] == "single":
                pats = pats[:1]
            elif self.cfg["loss"] == "set":
                cap = int(self.cfg.get("set_sample", 16))
                if len(pats) > cap:
                    pick = rng.choice(len(pats), size=cap, replace=False)
                    pats = [pats[k] for k in sorted(pick)]
            else:
                raise ValueError(self.cfg["loss"])
            exs.append(e)
            tg.append([patch_actions(p, e, self.T) for p in pats])
        return collate(exs, tg, self.T)

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        w, nw = (wi.id, wi.num_workers) if wi else (0, 1)
        step = self.start + w
        while True:
            yield self.batch(step)
            step += nw


def to_dev(b, device):
    return {k: v.to(device, non_blocking=True) for k, v in b.items()}


def train(cfg: dict, bank, T: int, out_dir: str, device, log=print, dataset=None, init: Optional[str] = None,
          nd: Optional[tuple] = None) -> str:
    """Train (or resume) one arm. Fixing-program options, all off by default: ``dataset(start_step)`` replaces the
    hole-bank stream (E073's correct/faulty mix); ``init`` continues from a checkpoint's weights (its network sizes;
    only the token cap T is taken from here); ``nd`` = (n, D) when there is no single bank; ``cfg["slots"]`` sets the
    network's new-gate slots (default 3)."""
    os.makedirs(out_dir, exist_ok=True)
    final, last = os.path.join(out_dir, "final.pt"), os.path.join(out_dir, "last.pt")
    if os.path.exists(final):
        log(f"[train] {final} exists; skipping")
        return final
    torch.manual_seed(int(cfg["seed"]))
    n, D = nd if nd is not None else (int(bank["meta"]["n"]), int(bank["meta"]["depth_limit"]))
    if init is not None:
        ck0 = torch.load(init, map_location="cpu", weights_only=False)
        ncfg = PatchNetConfig(**{**ck0["net_cfg"], "T": T})
        if ncfg.feat != feature_dim(n, D, ncfg.slots):
            raise ValueError(f"{init}: feature size {ncfg.feat} does not fit n={n}, D={D}")
    else:
        slots = int(cfg.get("slots", MAX_GATES))
        ncfg = PatchNetConfig(feat=feature_dim(n, D, slots), T=T, slots=slots, **cfg.get("net", {}))
    net = PatchNet(ncfg).to(device)
    if init is not None:
        net.load_state_dict(ck0["model"])
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg.get("weight_decay", 0.01),
                            betas=(0.9, 0.98))
    step, history = 0, []
    if os.path.exists(last):
        ck = torch.load(last, map_location=device, weights_only=False)
        if ck["cfg"] != cfg:
            raise RuntimeError(f"{last} was made from a different config; remove it or restore the config")
        net.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step, history = ck["step"], ck["history"]
        torch.set_rng_state(ck["torch_rng"])
        if device.type == "cuda" and ck.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(ck["cuda_rng"], device)
        log(f"[train] resumed at step {step}")
    ds = PatchBatches(bank, cfg, T, step) if dataset is None else dataset(step)
    log(f"[train] {sum(p.numel() for p in net.parameters()) / 1e6:.2f}M params; {ds.describe() if dataset else ''}"
        f"{'' if dataset else f'{len(ds.sampler.funcs)} functions, {ds.sampler.n_holes} holes eligible'}; T={T}; "
        f"device={device}" + (f"; continued from {init}" if init else ""))

    def ckpt(path):
        atomic_save({"model": net.state_dict(), "opt": opt.state_dict(), "step": step, "cfg": cfg,
                     "net_cfg": ncfg.to_dict(), "history": history, "torch_rng": torch.get_rng_state(),
                     "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None}, path)

    nw = int(cfg.get("num_workers", 4))
    loader = torch.utils.data.DataLoader(ds, batch_size=None, num_workers=nw, prefetch_factor=4 if nw else None,
                                         persistent_workers=False)
    it = iter(loader)
    install_signal_handlers()
    t0, agg = time.time(), []
    logf = open(os.path.join(out_dir, "train_log.jsonl"), "a")
    try:
        while step < cfg["steps"]:
            b = to_dev(next(it), device)
            for g in opt.param_groups:
                g["lr"] = lr_at(step, cfg)
            net.train()
            loss, exl = net.loss(b)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"nonfinite loss at step {step}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(net.parameters(), cfg.get("grad_clip", 1.0))
            opt.step()
            step += 1
            agg.append({"loss": float(loss), "p_target": float(exl.exp().mean()), "grad_norm": float(gn),
                        "seqs_per_example": float(len(b["seq_ex"]) / len(b["bound"]))})
            if step % cfg.get("log_every", 100) == 0 or step == cfg["steps"]:
                rec = {k: float(np.mean([a[k] for a in agg])) for k in agg[0]}
                rec.update(step=step, lr=lr_at(step - 1, cfg), sec=round(time.time() - t0, 1))
                history.append(rec)
                logf.write(json.dumps(rec) + "\n")
                logf.flush()
                log(f"[train] {rec}")
                agg = []
            if step % cfg.get("ckpt_every", 500) == 0:
                ckpt(last)
            if stop_requested():
                ckpt(last)
                raise Interrupted(f"stop requested at step {step}; checkpoint saved")
    finally:
        logf.close()
    ckpt(final)
    if os.path.exists(last):
        os.remove(last)
    return final


def load_net(path: str, device, T: Optional[int] = None) -> PatchNet:
    """A trained patch network in eval mode; ``T`` overrides the token cap (no weight depends on it)."""
    ck = torch.load(path, map_location=device, weights_only=False)
    nc = dict(ck["net_cfg"])
    if T is not None:
        nc["T"] = int(T)
    net = PatchNet(PatchNetConfig(**nc)).to(device)
    net.load_state_dict(ck["model"])
    return net.eval()


def evaluate(net: PatchNet, bank, holes: np.ndarray, spec: str, samples: int, batch: int, seed: int, device,
             log=print) -> Dict[str, np.ndarray]:
    """Per hole: success@1 (greedy), success@k (any of ``samples`` draws), reference recovery, wrong rows
    and gates after installing the greedy patch."""
    n, D, T = int(bank["meta"]["n"]), int(bank["meta"]["depth_limit"]), net.T
    R = 1 << n
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device=device).manual_seed(seed)
    H = len(holes)
    res = {k: np.zeros(H, np.float32) for k in ("succ1", "succk", "refrec", "wrong1", "gates1", "malformed1")}
    t0 = time.time()
    for s in range(0, H, batch):
        idx = holes[s:s + batch]
        hs = [hole_obj(bank, int(i), n, D) for i in idx]
        specs = [(h.care, h.req) for h in hs]
        if spec == "shuffled":
            perm = rng.permutation(len(hs))
            specs = [specs[p] for p in perm]
        exs = [featurize(h, T, c, r) for h, (c, r) in zip(hs, specs)]
        b = to_dev(collate(exs, None, T), device)
        g = net.decode(b, 0)
        smp = net.decode(b, samples, generator=gen) if samples else None
        for k, (h, e) in enumerate(zip(hs, exs)):
            j = s + k
            p = actions_to_patch(g[k, 0].tolist(), e, T)
            if p is None:
                res["malformed1"][j], res["wrong1"][j], res["gates1"][j] = 1, R, -1
            else:
                ok, wrong, gates = verify(h, p)
                res["succ1"][j] = ok
                res["wrong1"][j] = wrong if wrong >= 0 else R
                res["gates1"][j] = len(canonical(*p)[0]) if wrong >= 0 else -1
                res["malformed1"][j] = wrong < 0
                res["refrec"][j] = canonical(*p) == h.reference()
            if smp is not None:
                hit = False                                   # samples only; greedy is success@1
                for q in range(samples):
                    if hit:
                        break
                    pq = actions_to_patch(smp[k, q].tolist(), e, T)
                    hit = pq is not None and verify(h, pq)[0]
                res["succk"][j] = hit
        if (s // batch) % 20 == 0:
            log(f"[eval] {min(s + batch, H)}/{H} holes ({time.time() - t0:.0f}s), success@1 so far "
                f"{res['succ1'][:s + len(idx)].mean():.3f}")
    return res


def class_boot(values: np.ndarray, cls: np.ndarray, iters: int = 2000, seed: int = 0):
    """Hole-weighted mean and 95% interval, resampling NPN classes with replacement."""
    u, inv = np.unique(cls, return_inverse=True)
    s = np.bincount(inv, weights=values, minlength=len(u))
    c = np.bincount(inv, minlength=len(u)).astype(np.float64)
    rng = np.random.default_rng(seed)
    pick = rng.integers(len(u), size=(iters, len(u)))
    m = s[pick].sum(1) / np.maximum(c[pick].sum(1), 1)
    return float(values.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))
