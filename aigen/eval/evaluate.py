"""Sampling, scoring and metrics for every experiment (definitions: docs/evaluation.md).

``sample_cohort`` generates K samples (+1 greedy) per table in resumable chunks and
scores each circuit by exact simulation. ``table_metrics`` turns the per-sample records
into per-table metrics; ``summarize`` averages them; ``paired_bootstrap`` compares two
arms on the same tables.
"""
from __future__ import annotations

import hashlib
import json
import os
from math import comb
from typing import Dict, List, Optional

import numpy as np
import torch

from ..aig import AIG
from . import manifest as M
from ..data.store import bits_to_int
from ..model.sampler import generate
from ..model.state import best_literal_errors
from ..model.train import stop_requested, Interrupted


def _chunk_seed(seed: int, tag: str, chunk: int) -> int:
    h = hashlib.sha256(f"{seed}/{tag}/{chunk}".encode()).digest()
    return int.from_bytes(h[:8], "little") & ((1 << 62) - 1)


def score_circuit(n: int, gates: np.ndarray, ng: int, outs: np.ndarray, tts: List[int]):
    a = AIG(n, [tuple(int(x) for x in g) for g in gates[:ng]], [int(o) for o in outs]).prune()
    sim = a.simulate()
    wrong = sum(bin(s ^ t).count("1") for s, t in zip(sim, tts))
    return wrong == 0, wrong, a.num_gates, a.depth()


def sample_cohort(policy, tt_bits: np.ndarray, n: int, out_dir: str, tag: str, *, mode: str,
                  L_cap: int, w_max: int, g_cap: int, K: int = 16, temperature: float = 1.0,
                  tables_per_chunk: int = 32, seed: int = 0, device=None,
                  cond_tt_bits: Optional[np.ndarray] = None, log=print, policy_id: str = "unspecified",
                  on_mismatch: str = "regenerate") -> Dict[str, np.ndarray]:
    """Generate and score. ``tt_bits`` (T, m, R) are the true targets used for scoring;
    ``cond_tt_bits`` (default = tt_bits) is what the generator is conditioned on (the
    shuffled-T control passes an unrelated table here). Chunks are cached in
    ``out_dir/chunks`` so an interrupted evaluation resumes where it stopped; they are bound to
    a manifest (targets, ``policy_id`` such as the checkpoint hash, K, temperature, limits, chunk
    size) and regenerated if a later request differs."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cond = tt_bits if cond_tt_bits is None else cond_tt_bits
    T, m, R = tt_bits.shape
    S = K + 1                                                     # last sample = greedy
    cdir = os.path.join(out_dir, "chunks")
    binding = {"kind": "bottom_up_samples", "tables": int(T), "targets_sha": M.table_digest(tt_bits),
               "conditioning_sha": M.table_digest(cond), "policy": policy_id, "n": int(n), "mode": mode,
               "L_cap": int(L_cap), "w_max": int(w_max), "g_cap": int(g_cap), "K": int(K),
               "temperature": float(temperature), "tables_per_chunk": int(tables_per_chunk), "seed": int(seed),
               "stream": tag, "code_sha": M.code_digest(("aigen/model/sampler.py", "aigen/model/state.py", "aigen/aig.py")),
               "sampler_version": 1}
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
        c1 = min(T, c0 + tables_per_chunk)
        nt = c1 - c0
        tt = torch.from_numpy(np.repeat(cond[c0:c1], S, axis=0)).bool().to(device)
        greedy = torch.zeros(nt * S, dtype=torch.bool, device=device)
        greedy[S - 1::S] = True
        gen = torch.Generator(device=device).manual_seed(_chunk_seed(seed, tag, ci))
        g = generate(policy, tt, n, mode=mode, L_cap=L_cap, w_max=w_max, g_cap=g_cap,
                     temperature=temperature, greedy=greedy, generator=gen)
        rec = {k: np.zeros((nt, S), dtype=np.int32) for k in ("exact", "wrong", "size", "depth", "gen_gates")}
        rec["truncated"] = g.truncated.reshape(nt, S)
        for t in range(nt):
            for s in range(S):
                i = t * S + s
                ex, w, sz, dp = score_circuit(n, g.gates[i], int(g.ngates[i]), g.outputs[i], true_ints[c0 + t])
                rec["exact"][t, s], rec["wrong"][t, s], rec["size"][t, s], rec["depth"][t, s] = ex, w, sz, dp
                rec["gen_gates"][t, s] = g.ngates[i]
        G = max(1, int(g.ngates.max()))
        np.savez_compressed(path + ".tmp.npz", **rec,
                            gates=g.gates[:, :G].reshape(nt, S, G, 2).astype(np.int16),
                            ngates=g.ngates.reshape(nt, S), outputs=g.outputs.reshape(nt, S, m))
        os.replace(path + ".tmp.npz", path)
        log(f"[eval:{tag}] chunk {ci} tables {c0}-{c1}: exact@1={rec['exact'][:, :K].mean():.3f}")
    return load_records(out_dir)


COST_KEYS = ("cost_wall_s", "cost_net_calls", "cost_sim_states", "cost_gain_candidates")


def load_records(out_dir: str) -> Dict[str, np.ndarray]:
    """Per-sample records of a sampling run, in chunk order. Compute records (``cost_*``) are
    included when every chunk has them (chunks written before compute accounting do not)."""
    files = sorted(f for f in os.listdir(os.path.join(out_dir, "chunks")) if f.endswith(".npz")
                   and not f.endswith(".tmp.npz"))
    keys = ("exact", "wrong", "size", "depth", "gen_gates", "truncated")
    parts = []
    for f in files:                                    # read and close each chunk (Windows cannot move open files)
        with np.load(os.path.join(out_dir, "chunks", f)) as z:
            parts.append({k: z[k] for k in z.files if k in keys or k in COST_KEYS})
    out = {k: np.concatenate([p[k] for p in parts]) for k in keys}
    for k in COST_KEYS:
        if parts and all(k in p for p in parts):
            out[k] = np.concatenate([p[k] for p in parts])
    return out


def pass_at_k(c: np.ndarray, n: int, k: int) -> np.ndarray:
    """Unbiased pass@k (Chen et al., 2021) per table from c successes out of n."""
    return np.array([1.0 if n - ci < k else 1.0 - comb(n - ci, k) / comb(n, k) for ci in c])


def table_metrics(rec: Dict[str, np.ndarray], tt_bits: np.ndarray, n: int, ref_size: np.ndarray,
                  ref_depth: np.ndarray, L_cap: int) -> Dict[str, np.ndarray]:
    """Per-table metrics. Columns 0..K-1 are sampled, column K is greedy.

    Best-of-K metrics are named for what they are (``best_of_K_*``) and ``K`` is recorded with
    them. ``s_raw16`` and ``legacy_bitacc_best10`` are kept under their old names so old reports
    still compare, but they are legacy labels: ``s_raw16`` is the best of K (not of 16) and
    ``legacy_bitacc_best10`` the best of min(10, K)."""
    K = rec["exact"].shape[1] - 1
    ex = rec["exact"][:, :K].astype(bool)
    wrong = rec["wrong"][:, :K].astype(float)
    size = rec["size"][:, :K].astype(float)
    T, m, R = tt_bits.shape
    best_lit = best_literal_errors(torch.from_numpy(tt_bits).bool(), n).numpy().astype(float)
    c = ex.sum(1)
    out = {"exact_rate": c / K, "greedy_exact": rec["exact"][:, K].astype(float)}
    for k in (1, 4, 8, 16):
        if k <= K:
            out[f"pass@{k}"] = pass_at_k(c, K, k)
    with np.errstate(divide="ignore", invalid="ignore"):
        ne = (wrong / best_lit[:, None]).mean(1)
    out["ne"] = np.where(best_lit > 0, ne, np.nan)
    ratio = np.where(ex, ref_size[:, None] / np.maximum(size, 1), 0.0)
    out["s_raw1"] = 100 * ratio.mean(1)
    out["s_raw16"] = 100 * ratio.max(1)                     # legacy name: best of K, whatever K is
    out["K"] = np.full(T, float(K))
    out["best_of_K_score"] = 100 * ratio.max(1)
    out["best_of_K_exact"] = (c > 0).astype(float)
    out["best_of_K_bitacc"] = 1 - wrong.min(1) / (m * R)
    best_size = np.where(ex, size, np.inf).min(1)
    out["solved"] = c > 0
    out["best_exact_size"] = np.where(c > 0, best_size, np.nan)
    out["size_ratio"] = np.where(c > 0, best_size / ref_size, np.nan)       # gen / ref, lower = smaller
    out["smaller_than_ref"] = np.where(c > 0, (best_size < ref_size).astype(float), np.nan)
    best_idx = np.where(ex, size, np.inf).argmin(1)
    out["best_exact_depth"] = np.where(c > 0, rec["depth"][np.arange(T), best_idx], np.nan)
    out["ref_depth"] = ref_depth.astype(float)
    out["mean_depth"] = rec["depth"][:, :K].mean(1)
    out["depth_compliance"] = (rec["depth"][:, :K] <= L_cap).mean(1)
    out["truncated"] = rec["truncated"][:, :K].mean(1)
    out["mean_size"] = size.mean(1)
    # metrics as the prior project reported them (for comparison with the teammate's runs)
    out["legacy_bitacc_single"] = 1 - wrong[:, 0] / (m * R)
    out["legacy_bitacc_best10"] = 1 - wrong[:, :min(10, K)].min(1) / (m * R)
    out["legacy_exact_single"] = ex[:, 0].astype(float)
    # compute per table, summed over the K sampled columns (greedy excluded), where recorded
    for k in COST_KEYS:
        if k in rec:
            out["compute_" + k[len("cost_"):]] = np.asarray(rec[k], float)[:, :K].sum(1)
    return out


def stored_K(rec: Dict[str, np.ndarray]) -> int:
    """Number of stochastic samples per table in a sampling run's records (the last column is greedy)."""
    return int(rec["exact"].shape[1] - 1)


def summarize(tm: Dict[str, np.ndarray]) -> Dict[str, float]:
    s = {}
    for k, v in tm.items():
        v = np.asarray(v, dtype=float)
        s[k] = float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")
    s["tables"] = int(len(tm["exact_rate"]))
    s["solved_frac"] = float(np.mean(tm["solved"]))
    return s


def paired_bootstrap(a: np.ndarray, b: np.ndarray, iters: int = 10000, seed: int = 0) -> Dict[str, float]:
    """Mean of (a - b) over tables with a 95% percentile CI (tables with NaN dropped)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    d = a[ok] - b[ok]
    if len(d) == 0:
        return {"diff": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0}
    rng = np.random.default_rng(seed)
    means = np.empty(iters)
    for s in range(0, iters, 1000):
        idx = rng.integers(0, len(d), size=(min(1000, iters - s), len(d)))
        means[s:s + idx.shape[0]] = d[idx].mean(1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"diff": float(d.mean()), "lo": float(lo), "hi": float(hi), "n": int(len(d))}


def cosolved_size(tm_a: Dict[str, np.ndarray], tm_b: Dict[str, np.ndarray], K_a: int, K_b: int) -> Dict[str, object]:
    """Paired size guardrail (docs/evaluation.md): smallest exact circuit / reference, on the tables
    *both* runs solve. ``status`` is "ok", "undefined: no co-solved tables", or "undefined: sample
    budgets differ" (the smallest of K exact circuits depends on K, so unequal K is not compared)."""
    a, b = np.asarray(tm_a["size_ratio"], float), np.asarray(tm_b["size_ratio"], float)
    ok = np.isfinite(a) & np.isfinite(b)
    out: Dict[str, object] = {"n_cosolved": int(ok.sum()), "K": int(K_a), "K_other": int(K_b)}
    if K_a != K_b:
        out["status"] = f"undefined: sample budgets differ (K={K_a} vs K={K_b})"
        return out
    if not ok.any():
        out["status"] = "undefined: no co-solved tables"
        return out
    ma, mb = float(a[ok].mean()), float(b[ok].mean())
    out.update(status="ok", size_ratio=ma, size_ratio_other=mb, relative_change=ma / mb - 1,
               diff=paired_bootstrap(a[ok], b[ok]))
    return out


def shuffle_adjusted(ne_a: np.ndarray, ne_b: np.ndarray, ne_shuf_a: np.ndarray, ne_shuf_b: np.ndarray) -> Dict[str, float]:
    """Paired bootstrap of the per-table shuffled-adjusted difference
    (ne_a - ne_b) - (ne_shuf_a - ne_shuf_b): the change in normalized error beyond the same change in
    the shuffled-target control (used where a change of table frame can lower error with no learning)."""
    return paired_bootstrap(np.asarray(ne_a, float) - np.asarray(ne_shuf_a, float),
                            np.asarray(ne_b, float) - np.asarray(ne_shuf_b, float))


def npn_signature(bits: np.ndarray, n: int):
    """Conservative NPN-invariant signature of a multi-output table (m, R): equal
    signatures are treated as possibly equivalent (used to reject shuffled-T pairs)."""
    R = 1 << n
    r = np.arange(R)
    sig = []
    for t in bits.astype(bool):
        cands = []
        for f in ((t, ~t) if 2 * t.sum() == R else ((t,) if 2 * t.sum() < R else (~t,))):
            per = sorted(tuple(sorted((int(f[((r >> i) & 1) == 1].sum()), int(f[((r >> i) & 1) == 0].sum()))))
                         for i in range(n))
            cands.append((int(f.sum()), tuple(per)))
        sig.append(min(cands))
    return tuple(sig)


def shuffled_targets(tt_bits: np.ndarray, n: int, seed: int = 0) -> Dict[str, object]:
    """Derangement pi of the cohort such that table i is conditioned on table pi[i], which
    is never (possibly) NPN-equivalent to table i."""
    T = len(tt_bits)
    sigs = [npn_signature(tt_bits[i], n) for i in range(T)]
    rng = np.random.default_rng(seed)
    pi = rng.permutation(T)
    for _ in range(100):
        bad = [i for i in range(T) if pi[i] == i or sigs[pi[i]] == sigs[i]]
        if not bad:
            break
        for i in bad:
            j = int(rng.integers(T))
            pi[i], pi[j] = pi[j], pi[i]
    bad = [i for i in range(T) if pi[i] == i or sigs[pi[i]] == sigs[i]]
    if bad:
        raise RuntimeError(f"could not build a valid shuffled-T permutation ({len(bad)} conflicts)")
    return {"pi": pi, "cond": tt_bits[pi]}
