"""The generator's own states, captured once and shared (E067-E072).

``capture`` runs the ordinary sampler (``refinement_probe.step``: the same random numbers as ``flow.sample`` /
``probe.sample_scheduled``) from the uniform source and keeps, for each requested step k, the state *entering*
step k (after zero-based steps 0..k-1) and the feedback guess that step would see, plus the final sample and the
last step's top-choice circuit. Nothing about the sampler changes.

A bank file is ``<root>/<model>.npz``: ``rows`` (cohort rows used), ``table`` / ``sample`` per state, ``steps``
(captured k; 100 = the final sample), ``x`` / ``guess`` (len(steps), N, V) int16, ``tt`` (T, R) bool, ``grid``
(n, L, W), ``flow_steps``, and ``calls`` (network calls per state). A JSON sidecar holds its binding (checkpoint
digest, cohort, tables, samples, seed, code digest); a file whose binding differs is moved aside and recaptured.

Start names used by E067-E070: ``native_25`` / ``native_50`` / ``native_75`` = the state entering step
25 / 50 / 75 (after zero-based steps 24 / 49 / 74), ``native_final`` = the final sample.
"""
from __future__ import annotations

import json
import os
from typing import Dict, Optional

import numpy as np
import torch

from ..eval import manifest as M
from ..eval.evaluate import _chunk_seed
from .grid import FULL, GridSpec, allowed_mask, uniform_sample
from .refinement_probe import step

CODE = ("aigen/graph/state_bank.py", "aigen/graph/refinement_probe.py", "aigen/graph/flow.py", "aigen/graph/net.py",
        "aigen/graph/grid.py")
STARTS = {"native_25": 25, "native_50": 50, "native_75": 75, "native_final": 100}


def parse_steps(spec, flow_steps: int):
    """Config steps -> captured k: an int s means 'after zero-based step s' (k = s + 1); 'final' -> flow_steps."""
    out = []
    for s in spec:
        out.append(flow_steps if s == "final" else int(s) + 1)
    if sorted(set(out)) != out or out[0] < 1 or out[-1] > flow_steps:
        raise ValueError(f"capture steps must be increasing in 1..{flow_steps}: {spec}")
    return out


def is_default_sampler(sampler: Optional[dict], meta: dict) -> bool:
    """True when ``sampler`` (None, or {grid, steps}) is the ordinary sampler of the checkpoint."""
    if not sampler:
        return True
    return sampler.get("grid", "uniform") == "uniform" and int(sampler.get("steps", meta["steps"])) == int(meta["steps"])


def sampler_steps(sampler: Optional[dict], meta: dict) -> int:
    """Network calls of the sampler (the bank's ``flow_steps``)."""
    return int(meta["steps"]) if not sampler else int(sampler.get("steps", meta["steps"]))


@torch.no_grad()
def capture_scheduled(net, meta: dict, tt: np.ndarray, samples: int, sampler: dict, seed: int, tag: str, device,
                      batch: int = 256, log=print, stop=None) -> Dict[str, np.ndarray]:
    """The final sample under another time grid (E087: ``{grid: late_quadratic, steps: N}``) through
    ``probe.sample_scheduled``. The uniform source state of every chunk is drawn from the same generator seed as
    ``capture``'s, so the (table, sample) pairs and their starting noise match a default bank of the same cohort,
    seed and tag. Only the final sample is kept (steps = [N]); ``guess`` is the last step's top choice."""
    from .probe import sample_scheduled
    from .schedule import parse as parse_schedule, time_grid
    from .train import meta_grid
    g = meta_grid(meta)
    if meta["grid_mode"] != FULL or meta.get("prev_rule", False) or g.m != 1:
        raise ValueError("state banks need a single-output every-cell grid")
    spec = GridSpec.build(g, device)
    N = int(sampler["steps"])
    times = time_grid(sampler.get("grid", "uniform"), N)
    sched = parse_schedule(meta.get("schedule"))
    T, K = len(tt), samples
    table, sample = np.repeat(np.arange(T), K), np.tile(np.arange(K), T)
    Nst, V = len(table), g.num_vars
    xs = np.zeros((1, Nst, V), np.int16)
    gs = np.zeros((1, Nst, V), np.int16)
    net.eval()
    for ci, s in enumerate(range(0, Nst, batch)):
        if stop is not None:
            stop()
        idx = np.arange(s, min(Nst, s + batch))
        tb = torch.from_numpy(tt[table[idx]]).bool().to(device)
        on = torch.ones(len(idx), g.L, g.W, dtype=torch.bool, device=device)
        budget = torch.full((len(idx),), g.L, dtype=torch.long, device=device)
        gen = torch.Generator(device=device).manual_seed(_chunk_seed(seed, f"{tag}/capture", ci))
        last = {}

        def observe(k, x, lg, guess, previous, last=last):
            last["g"] = guess
        x = sample_scheduled(net, spec, on, tb, budget, steps=N, generator=gen, observer=observe, times=times,
                             schedule=sched)
        xs[0, idx] = x.cpu().numpy()
        gs[0, idx] = last["g"].cpu().numpy()
        if ci % 10 == 0:
            log(f"[bank] {tag}: {idx[-1] + 1}/{Nst} states ({sampler})")
    return {"table": table, "sample": sample, "steps": np.array([N]), "x": xs, "guess": gs,
            "tt": tt[:, 0].astype(bool), "grid": np.array([g.n, g.L, g.W]), "flow_steps": np.array(N),
            "calls": np.array(N)}


@torch.no_grad()
def capture(net, meta: dict, tt: np.ndarray, samples: int, steps_k, seed: int, tag: str, device,
            batch: int = 256, log=print, stop=None, sampler: Optional[dict] = None) -> Dict[str, np.ndarray]:
    """tt (T, 1, R) bool. Returns the bank arrays (see module doc). ``sampler`` other than the checkpoint's own
    uniform grid goes through ``capture_scheduled`` (final sample only)."""
    from .train import meta_grid
    if not is_default_sampler(sampler, meta):
        if list(steps_k) != [int(sampler["steps"])]:
            raise ValueError("a non-default sampler captures the final sample only (capture_steps: [final])")
        return capture_scheduled(net, meta, tt, samples, sampler, seed, tag, device, batch, log, stop)
    g = meta_grid(meta)
    if meta["grid_mode"] != FULL or meta.get("prev_rule", False) or g.m != 1:
        raise ValueError("state banks need a single-output every-cell grid")
    if meta.get("noise") and meta["noise"].get("sampler"):
        raise ValueError("this checkpoint uses a non-default sampler; the bank reproduces only the default one")
    spec = GridSpec.build(g, device)
    T, K, n_steps = len(tt), samples, int(meta["steps"])
    table, sample = np.repeat(np.arange(T), K), np.tile(np.arange(K), T)
    N, V = len(table), g.num_vars
    want = [k for k in steps_k if k < n_steps]
    xs = np.zeros((len(steps_k), N, V), np.int16)
    gs = np.zeros((len(steps_k), N, V), np.int16)
    net.eval()
    for ci, s in enumerate(range(0, N, batch)):
        if stop is not None:
            stop()
        idx = np.arange(s, min(N, s + batch))
        tb = torch.from_numpy(tt[table[idx]]).bool().to(device)
        on = torch.ones(len(idx), g.L, g.W, dtype=torch.bool, device=device)
        gen = torch.Generator(device=device).manual_seed(_chunk_seed(seed, f"{tag}/capture", ci))
        x = uniform_sample(allowed_mask(spec, on, FULL, False), gen)
        guess = None
        for k in range(n_steps):
            if k in want:
                j = steps_k.index(k)
                xs[j, idx] = x.cpu().numpy()
                gs[j, idx] = (guess if guess is not None else x).cpu().numpy()
            x, guess, _ = step(net, spec, x, guess, tb, k, n_steps, gen)
        if n_steps in steps_k:
            j = steps_k.index(n_steps)
            xs[j, idx] = x.cpu().numpy()
            gs[j, idx] = guess.cpu().numpy()
        if ci % 10 == 0:
            log(f"[bank] {tag}: {idx[-1] + 1}/{N} states")
    return {"table": table, "sample": sample, "steps": np.array(steps_k), "x": xs, "guess": gs,
            "tt": tt[:, 0].astype(bool), "grid": np.array([g.n, g.L, g.W]), "flow_steps": np.array(n_steps),
            "calls": np.array(n_steps)}


def bank_file(root: str, model: str) -> str:
    return os.path.join(root, f"{model}.npz")


def save(path: str, arrays: dict, binding: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path + ".tmp.npz", **arrays)
    os.replace(path + ".tmp.npz", path)
    with open(path + ".bind.json.tmp", "w") as f:
        json.dump(json.loads(json.dumps(binding, sort_keys=True, default=str)), f, indent=1, sort_keys=True)
    os.replace(path + ".bind.json.tmp", path + ".bind.json")


def is_current(path: str, binding: dict, log=print) -> bool:
    side = path + ".bind.json"
    if not os.path.exists(path):
        return False
    stored = json.load(open(side)) if os.path.exists(side) else None
    diff = M.differences(stored or {}, json.loads(json.dumps(binding, sort_keys=True, default=str)))
    if stored is None or diff:
        log(f"[bank] {path}: " + ("no binding" if stored is None else "inputs changed (" + ", ".join(diff) + ")")
            + "; recapturing")
        M.move_aside(path, log)
        M.move_aside(side, log)
        return False
    return True


def load(root: str, model: str) -> Dict[str, np.ndarray]:
    path = bank_file(root, model)
    if not os.path.exists(path):
        raise FileNotFoundError(f"state bank {path} is missing; run scripts/capture_states.py first")
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def start_states(bank: dict, start: str):
    """(x (N, V) int64, guess (N, V) int64, k) for a named native start."""
    k = STARTS[start]
    if start == "native_final":                             # the last step, whatever the sampler's length
        k = int(bank["flow_steps"]) if "flow_steps" in bank else max(bank["steps"].tolist())
    steps = bank["steps"].tolist()
    if k not in steps:
        raise KeyError(f"start {start} (step {k}) was not captured; steps {steps}")
    j = steps.index(k)
    return bank["x"][j].astype(np.int64), bank["guess"][j].astype(np.int64), k


def binding(ckpt: str, cohort: str, rows, tt, samples: int, steps_k, seed: int, extra: Optional[dict] = None) -> dict:
    return {"ckpt_sha": M.file_digest(ckpt), "cohort": cohort, "rows_sha": M.array_digest(np.asarray(rows)),
            "targets_sha": M.table_digest(tt), "samples": int(samples), "steps": list(map(int, steps_k)),
            "seed": int(seed), "code_sha": M.code_digest(CODE), **(extra or {})}
