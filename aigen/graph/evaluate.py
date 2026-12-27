"""Sampling and scoring for the whole-graph generator. Writes the same chunk format as
``aigen.eval.evaluate.sample_cohort`` so ``load_records`` / ``table_metrics`` / the report
are shared. Nothing is ever truncated here: the output is whatever the output wire
selects (no target-aware fallback).

Every model trajectory is also traced: at each step the best guess is simulated, which
gives the stop-on-match result (stop at the first guess that computes the table) next to
the raw result of the same trajectory. Stop-on-match checks against the table, so it is
always reported separately from raw numbers.

Cached chunks are bound to a manifest (``aigen.eval.manifest``): the ordered targets and
their truth-table hash, the network's parameter hash, K, temperature, sampler seed, grid,
chunk size and the sampling code. A request that differs moves the old chunks aside and
regenerates; chunks are never silently reused under other settings. Every chunk also records
its compute: wall time, network calls and exact-simulation work per sample."""
from __future__ import annotations

import os
import time
from typing import Dict, Optional

import numpy as np
import torch

from ..data.store import bits_to_int
from ..eval import manifest as M
from ..eval.evaluate import _chunk_seed, load_records
from ..layered import decode
from ..model.train import Interrupted, stop_requested
from ..model.train_data import RefSet
from .flow import sample
from .schedule import parse as parse_schedule
from .edit_noise import noise_cfg
from .grid import SHAPE, GridSpec, count_since, count_snapshot, simulate, uncounted
from .train import meta_grid


def table_shapes(meta: dict, rs: Optional[RefSet], T: int):
    """(cell_on (T, L, W), budget (T,)) given to the generator for each table. Shape mode
    reads the reference's per-layer gate counts; budget mode gives every table budget L."""
    g = meta_grid(meta)
    cell_on = np.zeros((T, g.L, g.W), dtype=bool)
    budget = np.full(T, g.L, dtype=np.int64)
    if meta["grid_mode"] == SHAPE:
        bad = []
        for t in range(T):
            G = int(rs.num_gates[t])
            lay = rs.layer[t, :G]
            w = np.bincount(lay, minlength=g.L + 1)
            if lay.max() > g.L or (w[1:] > g.W).any():
                bad.append(t)
                continue
            for l in range(1, int(lay.max()) + 1):
                cell_on[t, l - 1, :w[l]] = True
            budget[t] = int(lay.max())
        if bad:
            raise ValueError(f"{len(bad)} cohort references do not fit the {g.L}x{g.W} grid; "
                             "set train.grid.L / W explicitly")
    else:
        cell_on[:] = True
    return cell_on, budget


def widen_shapes(cell_on: np.ndarray, budget: np.ndarray, variant: str, seed: int = 0) -> np.ndarray:
    """Shapes a shape-given model can be handed without the reference's exact one. ``plus1`` /
    ``plus2`` add that many spare cells in random layers (a table with no room keeps what fits);
    ``depth_only`` fills every layer up to the depth, so only the depth is still given."""
    out = cell_on.copy()
    W = out.shape[2]
    rng = np.random.default_rng(seed)
    for t, b in enumerate(budget):
        if variant == "depth_only":
            out[t, :int(b)] = True
            continue
        for _ in range(int(variant[-1])):
            width = out[t, :int(b)].sum(1)
            room = np.flatnonzero(width < W)
            if len(room):
                l = int(room[rng.integers(len(room))])
                out[t, l, width[l]] = True
    return out


def stop_on_match_record(trace: dict, rec: dict, grid, true_ints, nt: int, S: int, steps: int) -> dict:
    """Per-sample stop-on-match result: the first guess that computes the conditioning
    table, scored against the true table, or the raw final sample if no guess ever did."""
    first = trace["first_match"].cpu().numpy().reshape(nt, S)
    wires = trace["match_wires"].cpu().numpy().reshape(nt, S, -1)
    out = {"sop_exact": rec["exact"].copy(), "sop_wrong": rec["wrong"].copy(), "sop_size": rec["size"].copy(),
           "sop_depth": rec["depth"].copy(), "sop_calls": np.full((nt, S), steps, dtype=np.int32)}
    for t, s in zip(*np.nonzero(first >= 0)):
        a = decode(wires[t, s], grid)
        wrong = sum(bin(u ^ v).count("1") for u, v in zip(a.simulate(), true_ints[t]))
        out["sop_exact"][t, s], out["sop_wrong"][t, s] = wrong == 0, wrong
        out["sop_size"][t, s], out["sop_depth"][t, s] = a.num_gates, a.depth()
        out["sop_calls"][t, s] = first[t, s] + 1
    out["first_match"] = first.astype(np.int16)
    out["match_steps"] = trace["match_steps"].cpu().numpy().reshape(nt, S).astype(np.int16)
    out["wrong_curve"] = trace["wrong_curve"].cpu().numpy().reshape(nt, S, steps).astype(np.int16)
    return out


def load_trace(out_dir: str) -> Optional[Dict[str, np.ndarray]]:
    """Trajectory records of a sampling run, or None for runs without them."""
    cdir = os.path.join(out_dir, "chunks")
    files = sorted(f for f in os.listdir(cdir) if f.endswith(".npz") and not f.endswith(".tmp.npz"))
    keys = ("exact", "sop_exact", "sop_wrong", "sop_size", "sop_calls", "first_match", "match_steps", "wrong_curve")
    parts = []
    for f in files:
        with np.load(os.path.join(cdir, f)) as z:
            if "sop_exact" not in z.files:
                return None
            parts.append({k: z[k] for k in keys})
    if not parts:
        return None
    return {k: np.concatenate([p[k] for p in parts]) for k in keys}


def solved_within(exact: np.ndarray, calls: np.ndarray, budget: int) -> np.ndarray:
    """(T,) bool: running a table's samples in order, spending ``calls`` network calls per
    sample, is an exact circuit reached within ``budget`` calls?"""
    return ((np.cumsum(calls, 1) <= budget) & exact.astype(bool)).any(1)


def trace_metrics(tr: Dict[str, np.ndarray], K: Optional[int] = None) -> Dict[str, np.ndarray]:
    """Per-table stop-on-match metrics over the K sampled columns (the greedy column is out). K defaults
    to the run's stored K; a K larger than stored is refused (it would count the greedy column as a
    sample, or pretend to a budget the run did not spend)."""
    stored = tr["exact"].shape[1] - 1
    K = stored if K is None else int(K)
    if K > stored:
        raise ValueError(f"trace has K={stored} sampled columns (+1 greedy); K={K} was requested")
    raw, sop = tr["exact"][:, :K].astype(bool), tr["sop_exact"][:, :K].astype(bool)
    calls = tr["sop_calls"][:, :K]
    first = tr["first_match"][:, :K]
    steps = tr["wrong_curve"].shape[2]
    out = {"sop_exact_rate": sop.mean(1), "sop_mean_calls": calls.mean(1), "ever_match_rate": (first >= 0).mean(1),
           "lost_correct_rate": ((first >= 0) & ~raw).mean(1)}
    full = np.full_like(calls, steps)
    for b in (steps, 4 * steps, K * steps):
        out[f"raw_solved@{b}"] = solved_within(raw, full, b).astype(float)
        out[f"sop_solved@{b}"] = solved_within(sop, calls, b).astype(float)
    curve = tr["wrong_curve"][:, :K].astype(float).mean(1)                # (T, steps)
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        out[f"guess_wrong@{frac:g}"] = curve[:, min(steps - 1, int(frac * steps))]
    return out


# Source files whose code determines the samples and their scores. This module and aigen/eval/evaluate.py
# also hold report-side metrics, so they are not hashed (editing a metric must not throw away samples);
# bump SAMPLER_VERSION instead when the sampling loop or chunk seeding below changes.
SAMPLING_CODE = ("aigen/graph/flow.py", "aigen/graph/grid.py", "aigen/graph/net.py", "aigen/graph/directo_layers.py",
                 "aigen/layered.py", "aigen/aig.py")
SAMPLER_VERSION = 1


def sampling_binding(net, meta: dict, tt_bits: np.ndarray, cond: np.ndarray, cell_on: np.ndarray, budget: np.ndarray,
                     *, K: int, temperature: float, tables_per_chunk: int, seed: int, stream: str,
                     roll_feedback: bool) -> dict:
    """What a set of sample chunks depends on (compared before cached chunks are reused)."""
    return {"kind": "graph_samples", "tables": int(len(tt_bits)), "targets_sha": M.table_digest(tt_bits),
            "conditioning_sha": M.table_digest(cond),
            "shapes_sha": M.array_digest(cell_on.astype(bool), budget.astype(np.int64)),
            "network_sha": M.state_digest(net.state_dict()) if net is not None else "uniform source",
            "feedback_off": sorted(getattr(net, "fb_off", ()) or ()), "K": int(K), "temperature": float(temperature),
            "tables_per_chunk": int(tables_per_chunk), "seed": int(seed), "stream": stream,
            "roll_feedback": bool(roll_feedback),
            "grid": {k: meta.get(k) for k in ("n", "m", "L", "W", "L_cap", "grid_mode", "prev_rule", "steps")},
            "code_sha": M.code_digest(SAMPLING_CODE), "sampler_version": SAMPLER_VERSION,
            # only when set, so default runs keep the bindings of their cached chunks (E080)
            **({"schedule": meta["schedule"]} if meta.get("schedule") else {})}


def sample_cohort_graph(net, meta: dict, tt_bits: np.ndarray, rs: Optional[RefSet], out_dir: str, tag: str, *,
                        K: int = 16, temperature: float = 1.0, tables_per_chunk: int = 32, seed: int = 0,
                        device=None, cond_tt_bits: Optional[np.ndarray] = None, log=print,
                        roll_feedback: bool = False, seed_tag: Optional[str] = None,
                        shape_variant: Optional[str] = None,
                        native_error_trace: bool = False,
                        on_mismatch: str = "regenerate") -> Dict[str, np.ndarray]:
    """K samples + 1 greedy per table, scored by exact simulation against ``tt_bits``.
    ``net=None`` samples the uniform source (random-source control). ``roll_feedback`` gives
    every table another table's guesses as feedback; ``seed_tag`` (default ``tag``) sets the
    random stream, so a counterfactual can share it with the run it is compared to.
    ``shape_variant`` replaces the reference's shape (see ``widen_shapes``). Cached chunks are
    reused only if their manifest matches this request (``on_mismatch``: "regenerate" moves them
    aside, "refuse" raises); a directory without a manifest is legacy and reused with a warning."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    g = meta_grid(meta)
    spec = GridSpec.build(g, device)
    cond = tt_bits if cond_tt_bits is None else cond_tt_bits
    T, m, R = tt_bits.shape
    S = K + 1
    cell_on_all, budget_all = table_shapes(meta, rs, T)
    if shape_variant:
        cell_on_all = widen_shapes(cell_on_all, budget_all, shape_variant)
    cdir = os.path.join(out_dir, "chunks")
    binding = sampling_binding(net, meta, tt_bits, cond, cell_on_all, budget_all, K=K, temperature=temperature,
                               tables_per_chunk=tables_per_chunk, seed=seed, stream=seed_tag or tag,
                               roll_feedback=roll_feedback)
    if native_error_trace:
        binding["native_error_trace"] = "sampled_after_step_v1"
    has = os.path.isdir(cdir) and any(f.endswith(".npz") and not f.endswith(".tmp.npz") for f in os.listdir(cdir))
    M.bind(out_dir, binding, has, on_mismatch=on_mismatch, stale_paths=[cdir], log=log, what=f"samples {tag}")
    os.makedirs(cdir, exist_ok=True)
    true_ints = [[bits_to_int(tt_bits[t, j]) for j in range(m)] for t in range(T)]
    for c0 in range(0, T, tables_per_chunk):
        ci = c0 // tables_per_chunk
        path = os.path.join(cdir, f"{ci:05d}.npz")
        if os.path.exists(path):
            continue
        if stop_requested():
            raise Interrupted(f"evaluation {tag} interrupted before chunk {ci}")
        t_start, snap = time.time(), count_snapshot()
        c1 = min(T, c0 + tables_per_chunk)
        nt = c1 - c0
        rep = lambda a: torch.from_numpy(np.repeat(a[c0:c1], S, axis=0)).to(device)  # noqa: E731
        tt, cell_on, budget = rep(cond).bool(), rep(cell_on_all), rep(budget_all)
        greedy = torch.zeros(nt * S, dtype=torch.bool, device=device)
        greedy[S - 1::S] = True
        gen = torch.Generator(device=device).manual_seed(_chunk_seed(seed, seed_tag or tag, ci))
        trace = {} if net is not None else None
        sampled_curve = torch.zeros(nt*S, meta["steps"], dtype=torch.int16, device=device) if native_error_trace else None
        def observe(k, state, _logits, _guess, _previous):
            with uncounted():
                _, out, _ = simulate(spec, state, cell_on)
            sampled_curve[:, k] = (out ^ tt).sum((1, 2)).to(torch.int16)
        x = sample(net, spec, cell_on, tt, budget, meta["grid_mode"], meta["prev_rule"], steps=meta["steps"],
                   temperature=temperature, greedy=greedy, generator=gen, trace=trace,
                   roll_feedback=S if roll_feedback else 0,
                   observer=observe if native_error_trace else None,
                   noise=noise_cfg(meta) if meta.get("noise") else None,
                   schedule=parse_schedule(meta.get("schedule"))).cpu().numpy()
        rec = {k: np.zeros((nt, S), dtype=np.int32) for k in ("exact", "wrong", "size", "depth", "gen_gates")}
        rec["truncated"] = np.zeros((nt, S), dtype=bool)
        aigs = []
        for t in range(nt):
            for s in range(S):
                i = t * S + s
                full = decode(x[i], g, prune=False)
                a = full.prune()
                wrong = sum(bin(u ^ v).count("1") for u, v in zip(a.simulate(), true_ints[c0 + t]))
                rec["exact"][t, s], rec["wrong"][t, s] = wrong == 0, wrong
                rec["size"][t, s], rec["depth"][t, s], rec["gen_gates"][t, s] = a.num_gates, a.depth(), full.num_gates
                aigs.append(a)
        extra = {}
        if trace is not None:
            extra = stop_on_match_record(trace, rec, g, true_ints[c0:c1], nt, S, meta["steps"])
        if native_error_trace:
            extra["sampled_wrong_curve"] = sampled_curve.cpu().numpy().reshape(nt, S, meta["steps"])
        # Compute per sample (every sample of a chunk does the same work): wall time of sampling and
        # scoring, network forward calls, exact simulations of grid states, single-wire edits scored.
        used = count_since(snap)
        per = lambda v: np.full((nt, S), v / (nt * S), dtype=np.float64)  # noqa: E731
        extra.update(cost_wall_s=per(time.time() - t_start),
                     cost_net_calls=np.full((nt, S), meta["steps"] if net is not None else 0, dtype=np.float64),
                     cost_sim_states=per(used["sim_states"]), cost_gain_candidates=per(used["gain_candidates"]))
        G = max(1, max(a.num_gates for a in aigs))
        gates = np.full((nt * S, G, 2), -1, dtype=np.int16)
        for i, a in enumerate(aigs):
            if a.num_gates:
                gates[i, :a.num_gates] = np.asarray(a.gates)
        np.savez_compressed(path + ".tmp.npz", **rec, gates=gates.reshape(nt, S, G, 2),
                            ngates=np.array([a.num_gates for a in aigs]).reshape(nt, S),
                            outputs=np.array([a.outputs for a in aigs]).reshape(nt, S, m),
                            wires=x.reshape(nt, S, -1).astype(np.int16), **extra)
        os.replace(path + ".tmp.npz", path)
        log(f"[eval:{tag}] chunk {ci} tables {c0}-{c1}: exact@1={rec['exact'][:, :K].mean():.3f}")
    out = load_records(out_dir)
    if out["exact"].shape != (T, S):
        raise RuntimeError(f"samples {tag} at {out_dir}: chunks hold {out['exact'].shape} records, expected {(T, S)} "
                           "(tables x (K + greedy)): stale or incomplete chunks")
    return out
