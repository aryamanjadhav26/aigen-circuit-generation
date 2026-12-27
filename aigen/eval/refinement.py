"""Provenance, paired table summaries and CLI setup shared by E041/E042."""
from __future__ import annotations

import argparse
import json
import os
import platform
import time

import numpy as np
import torch
import yaml

from . import manifest as M
from . import cohorts as C
from .analysis import REPO, cohort_tables, mean_ci, part_binding
from ..graph.grid import FULL, count_since, count_snapshot
from ..graph.train import meta_grid
from ..model.train import Interrupted, stop_requested

CODE = ("aigen/graph/refinement_probe.py", "aigen/eval/refinement.py", "aigen/graph/probe.py",
        "aigen/graph/flow.py", "aigen/graph/grid.py", "aigen/graph/net.py", "aigen/graph/train.py",
        "aigen/model/train_data.py", "aigen/eval/analysis.py", "aigen/eval/evaluate.py",
        "aigen/eval/cohorts.py", "aigen/eval/manifest.py", "scripts/recovery_curve.py",
        "aigen/layered.py", "aigen/data/store.py", "aigen/aig.py", "aigen/model/state.py",
        "aigen/graph/directo_layers.py")


def check_stop():
    if stop_requested():
        raise Interrupted("stop requested; completed table chunks are saved")


def load_inputs(script):
    ap = argparse.ArgumentParser(description=script)
    ap.add_argument("config")
    ap.add_argument("--preflight", action="store_true")
    ap.add_argument("--device", choices=("cpu", "cuda"))
    if script == "reward_alignment":
        ap.add_argument("--model", help="one independent checkpoint shard; final unfiltered run assembles cached parts")
    args = ap.parse_args()
    cfg_path = os.path.abspath(args.config)
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cpu":
        torch.set_num_threads(min(4, os.cpu_count() or 1))
    data_root = os.path.join(REPO, cfg.get("data_root", "datasets"))
    cohort = C.resolve(cfg["cohort"], data_root)
    if cohort.get("verified_by") not in ("tables", "file"):
        raise ValueError("these new diagnostics require a verified cohort; a legacy override is not sufficient")
    tabs = cohort_tables(cfg["cohort"], data_root, cfg["tables"])
    if len(tabs["tt"]) != cfg["tables"]:
        raise ValueError("requested table count exceeds the cohort")
    models, common = {}, None
    for name, md in cfg["models"].items():
        path = os.path.join(REPO, md["ckpt"])
        ck = torch.load(path, map_location="cpu", weights_only=False)  # missing model is fatal, never a partial PASS
        meta = ck["meta"]
        grid = meta_grid(meta)
        signature = (grid.n, grid.m, grid.L, grid.W, meta["steps"])
        if "expected_grid" in cfg and signature != tuple(cfg["expected_grid"]):
            raise ValueError(f"{name}: checkpoint grid/steps {signature} differ from preregistered {cfg['expected_grid']}")
        if meta["grid_mode"] != FULL or meta.get("prev_rule", False) or grid.m != 1 or grid.n != tabs["n"]:
            raise ValueError(f"{name}: requires matching single-output FULL grid, prev_rule=False")
        if common is not None and signature != common:
            raise ValueError("all models must share grid and sampler length for the common-state intervention")
        common = signature
        models[name] = {"path": path, "meta": meta, "sha": M.file_digest(path)}
    steps = common[-1]
    if cfg.get("K", 0) < 1 or cfg.get("tables_per_part", 0) < 1:
        raise ValueError("K and tables_per_part must be positive")
    if script == "reward_alignment":
        cap = cfg["capture_steps"]
        if not cap or cap != sorted(set(cap)) or min(cap) < 1 or max(cap) >= steps:
            raise ValueError("invalid capture steps")
        if min(cfg["draws"], cfg["proposal_cap"], cfg["pool_each"], cfg["simulation_batch"]) < 1:
            raise ValueError("invalid draw/search budgets")
    elif script == "edit_opportunities":
        cap = cfg["capture_steps"]
        if not cap or cap != sorted(set(cap)) or min(cap) < 1 or max(cap) + cfg["continuation_steps"] >= steps:
            raise ValueError("capture steps must be unique, >=1, and leave the full continuation horizon")
        if min(cfg["proposal_cap"], cfg["pool_each"], cfg["simulation_batch"]) < 1:
            raise ValueError("candidate and simulation budgets must be positive")
    else:
        if not 0 <= cfg["start_step"] < steps or cfg["placements"] < 1 or cfg["damage_gates"] < 1:
            raise ValueError("invalid start, placement or damage budget")
    extra_code = ("aigen/graph/reward.py", "scripts/edit_opportunities.py") if script == "reward_alignment" else ()
    binding = part_binding(None, cfg, CODE + (f"scripts/{script}.py",) + extra_code,
                           checkpoints={n: m["sha"] for n, m in models.items()},
                           targets_sha=M.table_digest(tabs["tt"]), rows=tabs["rows"].tolist(),
                           references_sha=M.file_digest(tabs["refs"]),
                           torch=torch.__version__, device=str(device))
    if args.preflight:
        print(f"[preflight] {cfg['id']}: {len(models)} checkpoints, {len(tabs['tt'])} verified targets, grid {common}; OK")
    return args, cfg_path, cfg, tabs, models, device, binding


class Meter:
    def __init__(self, net, device):
        self.device, self.calls, self.forwards = device, 0, 0
        self.handle = net.register_forward_pre_hook(self._hook)
        if device.type == "cuda":
            torch.cuda.synchronize()
        self.t0, self.snap = time.perf_counter(), count_snapshot()

    def _hook(self, module, args):
        self.calls += len(args[1])  # example-level forward calls, matching the existing compute convention
        self.forwards += 1

    def finish(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        self.handle.remove()
        return {"wall_s": time.perf_counter() - self.t0, "network_calls": self.calls,
                "batched_forwards": self.forwards, **count_since(self.snap)}


def pack(records, **extra):
    return {"records": np.array(json.dumps(records)), **extra}


def unpack(part):
    return json.loads(str(part["records"]))


def table_mean(records, field):
    """Equal table weights; exclude undefined measurements explicitly, never convert them to failures."""
    by = {}
    for r in records:
        val = r.get(field, float("nan"))
        if val is not None and np.isfinite(val):
            by.setdefault(r["table"], []).append(val)
    return {k: float(np.mean(v)) for k, v in by.items()}


def estimate(records, field):
    vals = table_mean(records, field)
    return {"tables": len(vals), **mean_ci(np.array(list(vals.values()))) } if vals else {
        "tables": 0, "diff": None, "lo": None, "hi": None}


def supported(est, minimum):
    return bool(est["tables"] >= 30 and est["diff"] >= minimum and est["lo"] > 0)


def runtime():
    return {"host": platform.node(), "platform": platform.platform(), "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
            "slurm_job": os.environ.get("SLURM_JOB_ID")}


def ci_text(est):
    if not est["tables"]:
        return "undefined (0 tables)"
    return f"{est['diff']:.4f} [{est['lo']:.4f}, {est['hi']:.4f}] (n={est['tables']})"
