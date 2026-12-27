"""Training loop for the whole-graph generator (same interrupt-safe conventions as
``aigen.model.train``: fixed step count, atomic checkpoints, resume from ``last.pt``).

Resuming is equivalent to not stopping: every batch is drawn from a NumPy stream seeded by
(seed, global step), whatever the number of workers or prefetching, and the checkpoint saves
and restores the torch CPU/CUDA, NumPy and Python random states. Each start or resume is
appended to ``restarts.jsonl`` in the run directory. A finished ``final.pt`` is reused only if
its saved hash of the resolved config and training data matches the request."""
from __future__ import annotations

import json
import os
import random
import socket
import time
from typing import Optional

import numpy as np
import torch

from ..eval import manifest as M
from ..layered import Grid
from ..model.train import Interrupted, _STOP, atomic_save, install_signal_handlers, lr_at, stop_requested
from ..model.train_data import RefSet, apply_npn, asap_sort, random_npn
from .flow import corrupt, fix_reward, masked_logits, wire_loss
from .grid import (FULL, RANDOM, SHAPE, SORTED, GridSpec, allowed_mask, count_since, count_snapshot,
                   encode_ref, fill_free_cells, fits, simulate)
from .edit_noise import EditNoise, noise_cfg
from .net import GraphNet, GraphNetConfig
from .placement import set_placement_targets
from .schedule import corrupt as corrupt_scheduled, parse as parse_schedule
from .reward import gradient_stats, reward_terms


def choose_grid(rs: RefSet, cfg: dict) -> Grid:
    """Grid size from the training references, unless ``cfg['grid']`` gives L / W.
    Shape mode covers every reference; budget mode uses the ``width_quantile`` of layer
    widths (references wider than W are left out of training)."""
    G = rs.num_gates
    depth = np.array([int(rs.layer[i, :G[i]].max()) if G[i] else 0 for i in range(len(rs))])
    width = np.array([int(np.bincount(rs.layer[i, :G[i]]).max()) if G[i] else 0 for i in range(len(rs))])
    gc = cfg.get("grid", {}) or {}
    q = 1.0 if cfg["grid_mode"] == SHAPE else gc.get("width_quantile", 0.99)
    L = int(gc.get("L") or depth.max())
    W = int(gc.get("W") or np.ceil(np.quantile(width[G > 0], q)))
    return Grid(rs.n, rs.m, L, W)


def grid_meta(rs: RefSet, cfg: dict) -> dict:
    g = choose_grid(rs, cfg)
    return {"family": "graph", "n": rs.n, "m": rs.m, "L": g.L, "W": g.W, "L_cap": g.L,
            "grid_mode": cfg["grid_mode"], "prev_rule": bool(cfg.get("prev_rule", cfg["grid_mode"] == SHAPE)),
            "steps": int(cfg.get("flow_steps", 100)), "cell_order": cfg.get("cell_order", RANDOM),
            **({"noise": dict(cfg["noise"])} if cfg.get("noise") else {}),
            **({"sample_realization": cfg["sample_realization"]} if cfg.get("sample_realization") else {}),
            # E079 / E080: recorded only when not the default, so earlier checkpoints' metadata is unchanged
            **({"placement_loss": cfg["placement_loss"]} if cfg.get("placement_loss", "cell") != "cell" else {}),
            **({"schedule": parse_schedule(cfg.get("schedule"))} if parse_schedule(cfg.get("schedule")) else {})}


def meta_grid(meta: dict) -> Grid:
    return Grid(meta["n"], meta["m"], meta["L"], meta["W"])


def make_example(rs: RefSet, i: int, grid: Grid, meta: dict, rng, augment: bool, budget: Optional[int] = None,
                 noise: Optional[EditNoise] = None):
    G = int(rs.num_gates[i])
    gates, layer, outs, tt = rs.gates[i, :G], rs.layer[i, :G], rs.outs[i], rs.tt[i]
    if augment:
        gates, outs, tt = apply_npn(gates, outs, tt, rs.n, *random_npn(rs.n, rs.m, rng))
        gates, layer, nv = asap_sort(gates, rs.n)       # NPN keeps ASAP order; resort for safety
        outs = 2 * nv[outs >> 1] + (outs & 1)
    D = int(layer.max())
    if meta["grid_mode"] == SHAPE:
        b = D
    else:
        b = budget if budget is not None else int(rng.integers(D, grid.L + 1))
    enc = encode_ref(gates, layer, outs, grid, meta["grid_mode"], b, meta["prev_rule"], rng,
                     cell_order=meta.get("cell_order", RANDOM))
    if enc is None:
        return None
    x1, cell_on = enc
    if noise is not None:                               # edit-shaped noise: the corrupted state is made here
        return {"cell_on": cell_on, "tt": tt.astype(bool), "budget": b, **noise(x1, cell_on, tt.astype(bool), rng)}
    return {"x1": x1, "cell_on": cell_on, "tt": tt.astype(bool), "budget": b}


def collate(ex):
    t = lambda k, dt=None: torch.from_numpy(np.stack([e[k] for e in ex]))  # noqa: E731
    out = {"x1": t("x1"), "cell_on": t("cell_on"), "tt": t("tt"),
           "budget": torch.tensor([e["budget"] for e in ex], dtype=torch.long)}
    for k in ("xt", "t", "target_on", "touched"):
        if k in ex[0]:
            out[k] = t(k)
    return out


class WireBatches(torch.utils.data.IterableDataset):
    """Endless training batches. Batch number ``step`` is a function of (seed, step) only: worker w of
    nw yields steps start + w, start + w + nw, ..., and the DataLoader returns workers' batches in
    turn, so the stream is the same with any number of workers and after any resume."""

    def __init__(self, rs: RefSet, meta: dict, batch_size: int, augment: bool, seed: int, start_step: int = 0):
        self.rs, self.meta, self.bs, self.augment = rs, meta, batch_size, augment
        self.seed, self.start_step = seed, start_step
        self.grid = meta_grid(meta)
        self.idx = np.array([i for i in range(len(rs)) if fits(rs.layer[i], int(rs.num_gates[i]), self.grid)])
        nc = noise_cfg(meta)
        self.noise = EditNoise(self.grid, nc) if nc["kind"] == "edits" else None
        # E076: several realizations per function (rows sharing a func_id); draw a function uniformly, then one
        # of its realizations, so every function contributes equally whatever its realization count
        self.groups = None
        how = meta.get("sample_realization")
        if how == "balanced_per_function":
            fid = np.asarray(rs.func_id)[self.idx]
            order = np.argsort(fid, kind="stable")
            _, start, count = np.unique(fid[order], return_index=True, return_counts=True)
            self.groups = [self.idx[order[s:s + c]] for s, c in zip(start, count)]
        elif how is not None:
            raise ValueError(f"unknown sample_realization: {how}")

    def draw(self, rng) -> int:
        if self.groups is None:
            return int(self.idx[rng.integers(len(self.idx))])
        g = self.groups[rng.integers(len(self.groups))]
        return int(g[rng.integers(len(g))])

    def batch(self, step: int):
        rng = np.random.default_rng([self.seed, int(step)])
        ex = []
        while len(ex) < self.bs:
            e = make_example(self.rs, self.draw(rng), self.grid, self.meta,
                             rng, self.augment, noise=self.noise)
            if e is not None:
                ex.append(e)
        return collate(ex)

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        w, nw = (wi.id, wi.num_workers) if wi else (0, 1)
        step = self.start_step + w
        while True:
            yield self.batch(step)
            step += nw


def first_pass_guess(net, spec, xt, cell_on, tt, t, budget, allowed, p_fb, passes: int = 1):
    """Self-conditioning: for a random share of the batch, a gradient-free pass without
    feedback gives the best guess the second pass will see. With ``passes`` > 1 the guess is
    refined by further gradient-free passes, each fed the previous pass's guess, as at sampling
    time, where the feedback guess comes from a pass that itself had feedback (E039).
    Returns (guess, fb_on, stats)."""
    fb_on = torch.rand(xt.shape[0], device=xt.device) < p_fb
    guess = xt.clone()
    stats = {"fb_guess_exact": float("nan")}
    if fb_on.any():
        was_training = net.training
        net.eval()
        g = None
        for _ in range(max(1, int(passes))):
            with torch.no_grad(), torch.autocast(xt.device.type, dtype=torch.bfloat16,
                                                  enabled=xt.device.type == "cuda"):
                lg = net(spec, xt[fb_on], cell_on[fb_on], tt[fb_on], t[fb_on], budget[fb_on], guess=g)
            g = masked_logits(lg, allowed[fb_on]).argmax(-1)
        net.train(was_training)
        guess[fb_on] = g
        _, outs, _ = simulate(spec, guess[fb_on], cell_on[fb_on])
        stats["fb_guess_exact"] = ((outs ^ tt[fb_on]).sum((1, 2)) == 0).float().mean().item()
    return guess, fb_on, stats


def step_loss(net, spec, meta, batch, device, check_legal=False, p_fb=0.5, reward_weight=0.0, reward_tmin=0.0,
              sc_passes_max: int = 1, reward_mode="local", reward_samples=4, reward_diagnostics=False,
              reward_generator=None, measure_gradients=False, gradient_observer=None):
    if reward_mode not in ("local", "none", "joint"):
        raise ValueError(f"unknown reward mode: {reward_mode}")
    x1 = batch["x1"].to(device)
    cell_on = batch["cell_on"].to(device)
    tt = batch["tt"].to(device)
    budget = batch["budget"].to(device)
    allowed = allowed_mask(spec, cell_on, meta["grid_mode"], meta["prev_rule"])
    target_on = cell_on
    edit = "xt" in batch
    if edit:                                            # edit-shaped noise, made in the data loader
        xt, t = batch["xt"].to(device), batch["t"].to(device)
        target_on, touched = batch["target_on"].to(device), batch["touched"].to(device)
    elif meta["grid_mode"] == FULL:
        x1, target_on = fill_free_cells(spec, x1, allowed)
    if check_legal:
        ok = allowed.gather(2, x1[:, :, None]).all() and (not edit or allowed.gather(2, xt[:, :, None]).all())
        if not ok:
            raise AssertionError("a reference (or corrupted) wire is illegal under the grid mask")
    schedule = parse_schedule(meta.get("schedule"))
    if edit and schedule is not None:
        raise ValueError("a layer schedule is defined for the per-wire noise only")
    if not edit:
        t = torch.rand(x1.shape[0], device=device)
        # E080: per-layer keep probability; the linear default is today's ``corrupt``, same random draws
        xt = corrupt(x1, allowed, t) if schedule is None else corrupt_scheduled(spec, schedule, x1, allowed, t)
    guess, fb_on, stats = None, None, {}
    if net.cfg.feedback != "none":
        passes = 1 if sc_passes_max <= 1 else int(torch.randint(1, sc_passes_max + 1, (1,)).item())
        guess, fb_on, stats = first_pass_guess(net, spec, xt, cell_on, tt, t, budget, allowed, p_fb, passes)
        stats["sc_passes"] = float(passes)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        logits = net(spec, xt, cell_on, tt, t, budget, guess=guess, fb_on=fb_on)
    placement = meta.get("placement_loss", "cell")
    pinfo = {}
    if placement == "set":                              # E079: unanchored gates matched to cells of their layer
        if edit or meta["grid_mode"] != FULL:
            raise ValueError("the set placement loss is defined for per-wire noise on the every-cell grid")
        x1, target_on, pinfo = set_placement_targets(spec, logits, allowed, x1, xt, target_on, cell_on)
    elif placement != "cell":
        raise ValueError(f"unknown placement_loss: {placement}")
    if edit and noise_cfg(meta)["balance"]:
        loss, info = wire_loss(spec, logits, allowed, x1, target_on, touched=touched)
    else:
        loss, info = wire_loss(spec, logits, allowed, x1, target_on)
    info.update(pinfo)
    info.update(stats)
    if reward_diagnostics or reward_mode == "joint":
        if fb_on is None:
            raise ValueError("functional reward diagnostics require feedback")
        names = ("local_reward", "joint_surrogate", "joint_sample_accuracy", "ce_grad_norm",
                 "local_grad_norm", "joint_grad_norm", "local_ce_grad_cosine", "joint_ce_grad_cosine")
        info.update({k: float("nan") for k in names})
        use = fb_on & (t >= reward_tmin)
        info["reward_examples"] = int(use.sum())
        if use.any():
            local, joint, values = reward_terms(spec, logits[use], allowed[use], guess[use], cell_on[use],
                                                 tt[use], reward_samples, reward_generator)
            info.update(values)
            if gradient_observer is not None:
                gradient_observer(loss, local)
            if measure_gradients:
                info.update(gradient_stats(loss, local, joint, net.parameters(), reward_weight))
            if reward_mode != "none":
                loss = loss - reward_weight * (local if reward_mode == "local" else joint)
    elif reward_weight > 0 and reward_mode != "none":
        info["fix_reward"] = float("nan")
        use = fb_on & (t >= reward_tmin)                  # late only: early guesses are mostly noise
        if use.any():
            reward = fix_reward(spec, logits[use], allowed[use], guess[use], cell_on[use], tt[use]).mean()
            loss = loss - reward_weight * reward
            info["fix_reward"] = reward.item()
    return loss, info


def build_from_ckpt(ck: dict, device) -> GraphNet:
    net = GraphNet(GraphNetConfig(**ck["net_cfg"])).to(device)
    net.load_state_dict(ck["model"])
    return net.eval()


def rng_state() -> dict:
    st = {"torch": torch.get_rng_state(), "numpy": np.random.get_state(), "python": random.getstate()}
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def set_rng_state(st: dict, log=print) -> None:
    torch.set_rng_state(st["torch"].cpu() if hasattr(st["torch"], "cpu") else st["torch"])
    np.random.set_state(st["numpy"])
    random.setstate(st["python"])
    if "cuda" in st and torch.cuda.is_available():
        if len(st["cuda"]) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all([s.cpu() for s in st["cuda"]])
        else:
            log(f"[train] WARNING: checkpoint has {len(st['cuda'])} CUDA RNG states, this machine "
                f"{torch.cuda.device_count()} devices; CUDA random streams not restored")


def train_binding(cfg: dict, rs: RefSet) -> dict:
    """What a checkpoint depends on: the resolved training config and the training references."""
    data = M.array_digest(np.asarray(rs.tt).astype(bool), np.asarray(rs.gates), np.asarray(rs.num_gates),
                          np.asarray(rs.outs))
    binding = {"cfg_sha": M.config_digest(cfg), "data_sha": data, "refs": int(len(rs))}
    if cfg.get("init_checkpoint"):
        binding["initializer_sha"] = M.file_digest(cfg["init_checkpoint"])
        binding["training_code_sha"] = M.code_digest(("aigen/graph/train.py", "aigen/graph/flow.py",
            "aigen/graph/reward.py", "aigen/graph/grid.py", "aigen/graph/net.py", "aigen/model/train.py",
            "aigen/model/train_data.py", "aigen/graph/directo_layers.py", "aigen/layered.py",
            "aigen/data/store.py", "aigen/eval/manifest.py", "scripts/run_experiment.py"))
    if cfg.get("transition"):
        from .transition import CODE, ready_for
        binding["transition_ready_sha"] = ready_for(cfg, rs)["sha"]
        binding["transition_code_sha"] = M.code_digest(CODE)
    return binding


def initialize_weights(net, meta, cfg, binding, device):
    """Explicit fine-tuning initializer; never masquerades as a resumed run."""
    ck = torch.load(cfg["init_checkpoint"], map_location=device, weights_only=False)
    if ck["net_cfg"] != net.cfg.to_dict():
        raise ValueError("initializer architecture differs")
    for key in ("n", "m", "L", "W", "grid_mode", "prev_rule", "steps"):
        if ck["meta"].get(key) != meta.get(key):
            raise ValueError(f"initializer metadata differs: {key}")
    if ck.get("binding", {}).get("data_sha") != binding["data_sha"]:
        raise ValueError("initializer training data are absent/unverified or different")
    parent_position = ck["step"] + (ck["cfg"].get("data_step_offset", 0) if cfg.get("transition") else 0)
    if parent_position != cfg.get("data_step_offset", 0):
        raise ValueError("data stream offset must match initializer training step")
    if ck["cfg"]["seed"] != cfg["seed"]:
        raise ValueError("initializer seed differs from paired fine-tuning seed")
    net.load_state_dict(ck["model"], strict=True)


def _check_binding(path: str, ck: dict, want: dict, cfg: dict, log) -> None:
    got = ck.get("binding")
    if got is None:
        if ck.get("cfg") != cfg:
            diff = M.differences(ck.get("cfg") or {}, cfg)
            raise M.ManifestMismatch(f"{path} predates config hashes and its saved config differs from the request ("
                                     + "; ".join(f"{k}: saved {a}, requested {b}" for k, (a, b) in diff.items())
                                     + "). Use --redo train_<arm> or another run id.")
        log(f"[train] WARNING: {path} predates config hashes (legacy); its saved config equals the request, but its "
            "training data and random states are unverified; reusing it")
        return "legacy"
    diff = M.differences(got, want)
    if diff:
        raise M.ManifestMismatch(f"{path} was trained under a different config or data: "
                                 + "; ".join(f"{k}: saved {a}, requested {b}" for k, (a, b) in diff.items())
                                 + ". Use --redo train_<arm> (moves the old checkpoint aside) or another run id.")


def _log_restart(out_dir: str, step: int, binding: dict) -> None:
    rec = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "from_step": int(step), "host": socket.gethostname(),
           "git": M.git_revision(), "slurm_job": os.environ.get("SLURM_JOB_ID"),
           "slurm_restart": os.environ.get("SLURM_RESTART_COUNT"), **binding}
    with open(os.path.join(out_dir, "restarts.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")


def train(cfg: dict, rs: RefSet, out_dir: str, device: Optional[torch.device] = None,
          eval_fn=None, log=print) -> str:
    """Train (or resume) and return the path of ``final.pt``. Config keys as in
    ``aigen.model.train.train`` plus grid_mode, prev_rule, grid, flow_steps, feedback, p_fb.
    An existing ``final.pt`` (or ``last.pt``) is used only if it was made from the same resolved
    config and training data; otherwise this raises ``ManifestMismatch``."""
    os.makedirs(out_dir, exist_ok=True)
    final, last = os.path.join(out_dir, "final.pt"), os.path.join(out_dir, "last.pt")
    binding = train_binding(cfg, rs)
    if os.path.exists(final):
        how = _check_binding(final, torch.load(final, map_location="cpu", weights_only=False), binding, cfg, log)
        log(f"[train] {final} exists and " + ("is a legacy checkpoint accepted on its saved config" if how == "legacy"
                                              else "matches the request") + "; skipping")
        return final
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg["seed"])
    meta = grid_meta(rs, cfg)
    spec = GridSpec.build(meta_grid(meta), device)
    net_cfg = GraphNetConfig(n=rs.n, m=rs.m, L=meta["L"], W=meta["W"], feedback=cfg.get("feedback", "none"),
                             rank_emb=meta["cell_order"] == SORTED, **cfg.get("net", {}))
    net = GraphNet(net_cfg).to(device)
    if cfg.get("init_checkpoint") and not os.path.exists(last):
        initialize_weights(net, meta, cfg, binding, device)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg.get("weight_decay", 0.01),
                            betas=(0.9, 0.98))
    step, history, restarts = 0, [], []
    compute = {}
    auxiliary = None
    saved_auxiliary = None
    if os.path.exists(last):
        ck = torch.load(last, map_location=device, weights_only=False)
        _check_binding(last, ck, binding, cfg, log)
        net.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step, history, restarts = ck["step"], ck.get("history", []), ck.get("restarts", [])
        compute = ck.get("compute", {})
        saved_auxiliary = ck.get("transition_state")
        if "rng" in ck:
            set_rng_state(ck["rng"], log)
            log(f"[train] resumed from step {step} (random states restored)")
        else:
            log(f"[train] WARNING: resumed from step {step} of a checkpoint without random states (legacy): "
                "the rest of the run is not identical to an uninterrupted one")
    restarts.append({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "from_step": int(step)})
    _log_restart(out_dir, step, binding)
    ds = WireBatches(rs, meta, cfg["batch_size"], cfg.get("augment", False), cfg["seed"],
                     step + int(cfg.get("data_step_offset", 0)))
    meta["train_refs"], meta["train_refs_fit"] = int(len(rs)), int(len(ds.idx))
    if cfg.get("transition"):
        from pathlib import Path
        from .transition import Auxiliary, ready_for
        auxiliary = Auxiliary(cfg, rs, Path(out_dir).parents[2] / "transition_banks",
                              ready_for(cfg, rs), saved_auxiliary)
    n_params = sum(p.numel() for p in net.parameters())
    log(f"[train] {n_params / 1e6:.2f}M params, meta={meta}, device={device}")
    previous_wall = compute.get("wall_s", 0.)
    compute_start = time.perf_counter()

    def ckpt(path):
        compute["wall_s"] = previous_wall + time.perf_counter() - compute_start
        atomic_save({"model": net.state_dict(), "opt": opt.state_dict(), "step": step, "cfg": cfg,
                     "net_cfg": net_cfg.to_dict(), "meta": meta, "history": history, "binding": binding,
                     "rng": rng_state(), "restarts": restarts, "compute": compute,
                     **({"transition_state": auxiliary.state} if auxiliary is not None else {})}, path)

    nw = cfg.get("num_workers", 0)
    if step == 0 and 0 in cfg.get("save_steps", []):
        ckpt(os.path.join(out_dir, "step_000000.pt"))
    # its own generator: creating the iterator must not draw from the global stream restored above
    loader = torch.utils.data.DataLoader(ds, batch_size=None, num_workers=nw, prefetch_factor=4 if nw else None,
                                         generator=torch.Generator().manual_seed(int(cfg["seed"])))
    it = iter(loader)
    install_signal_handlers()
    t0, agg = time.time(), []
    logf = open(os.path.join(out_dir, "train_log.jsonl"), "a")
    try:
        while step < cfg["steps"]:
            if auxiliary is not None:
                if step % cfg["transition"]["refresh_every"] == 0:
                    # Durable optimizer/RNG boundary exists before any bank part is generated.
                    ckpt(last)
                auxiliary.ensure(net, spec, meta, step)
                compute.setdefault("transition_banks", {})[str(auxiliary.bank.refresh)] = {
                    "sha": auxiliary.bank.sha, **auxiliary.bank.manifest}
                if step % cfg["transition"]["refresh_every"] == 0:
                    ckpt(last)
            batch = next(it)
            for g in opt.param_groups:
                g["lr"] = lr_at(step, cfg)
            net.train()
            # Stateless per-update stream isolates joint draws from corruption, dropout and feedback.
            reward_gen = torch.Generator(device=device).manual_seed(
                1000003 * int(cfg["seed"]) + 9176 * (step + int(cfg.get("data_step_offset", 0))) + 73)
            counts_before = count_snapshot()
            calls = [0, 0]
            def count_forward(_module, args):
                calls[0] += len(args[1])
                calls[1] += 1
            hook = net.register_forward_pre_hook(count_forward) if cfg.get("reward_diagnostics") else None
            anchor_components = {}
            def observe_anchor(ce, local):
                anchor_components.update(ce=ce, weighted_local=-cfg.get("reward_weight", 0.)*local)
            loss, info = step_loss(net, spec, meta, batch, device, check_legal=step < 50,
                                   p_fb=cfg.get("p_fb", 0.5), reward_weight=cfg.get("reward_weight", 0.0),
                                   reward_tmin=cfg.get("reward_tmin", 0.0),
                                   sc_passes_max=cfg.get("sc_passes_max", 1),
                                   reward_mode=cfg.get("reward_mode", "local"), reward_samples=cfg.get("reward_samples", 4),
                                   reward_diagnostics=cfg.get("reward_diagnostics", False), reward_generator=reward_gen,
                                   measure_gradients=bool(cfg.get("gradient_every")) and step % cfg["gradient_every"] == 0,
                                   gradient_observer=observe_anchor if auxiliary is not None else None)
            if auxiliary is not None:
                loss, auxiliary_info = auxiliary.loss(net, spec, meta, step, loss, anchor_components)
                info.update(auxiliary_info)
                if not torch.isfinite(loss):
                    raise FloatingPointError("nonfinite transition training loss")
            if cfg.get("reward_diagnostics"):
                hook.remove()
                info.update({f"compute_{k}": v for k, v in count_since(counts_before).items()})
                info.update(compute_network_calls=calls[0], compute_batched_forwards=calls[1])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(net.parameters(), cfg.get("grad_clip", 1.0))
            if auxiliary is not None and not torch.isfinite(gn):
                raise FloatingPointError("nonfinite transition training gradient")
            opt.step()
            if cfg.get("reward_diagnostics"):
                for key, value in info.items():
                    if key.startswith("compute_"):
                        compute[key] = compute.get(key, 0) + value
                if device.type == "cuda":
                    info["peak_cuda_bytes"] = max(compute.get("peak_cuda_bytes", 0), torch.cuda.max_memory_allocated(device))
                    compute["peak_cuda_bytes"] = info["peak_cuda_bytes"]
            step += 1
            info["grad_norm"] = float(gn)
            if auxiliary is not None:
                info["gradient_clipped"] = float(gn > cfg.get("grad_clip", 1.0))
            agg.append(info)
            if step % cfg.get("log_every", 100) == 0 or step == cfg["steps"]:
                rec = {}
                for key in set().union(*(a.keys() for a in agg)):
                    values = [a[key] for a in agg if key in a and np.isfinite(a[key])]
                    rec[key] = float(np.mean(values)) if values else float("nan")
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
            if step in cfg.get("save_steps", []):
                ckpt(os.path.join(out_dir, f"step_{step:06d}.pt"))
            if stop_requested():
                ckpt(last)
                raise Interrupted(f"signal {_STOP['sig']} at step {step}; checkpoint saved")
    finally:
        logf.close()
    ckpt(final)
    if os.path.exists(last):
        os.remove(last)
    return final
