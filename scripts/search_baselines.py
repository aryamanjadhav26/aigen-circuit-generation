#!/usr/bin/env python
"""What bit accuracy comes with no learning, and what a sample is worth to rule-based correction.

    python scripts/search_baselines.py experiments/E027_search_baselines/config.yaml

No training. On each cohort: random wiring, single-wire search with restarts, the same with whole-gate
replacement, the truncated and the full textbook split. On each source's saved samples: their scores
against search, and guaranteed correction (output XOR a circuit for the wrong rows), checked by exact
simulation and ABC. Finished parts are kept under runs/<id>/parts, and a source whose samples are not
there yet is reported as missing, so running this again later fills it in.
"""
from __future__ import annotations

import os
import random
import sys
import time

import numpy as np
import torch
import yaml

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO)

from aigen import abc as ABC  # noqa: E402
from aigen.data.store import bits_to_int  # noqa: E402
from aigen.eval.analysis import (Parts, cohort_tables, default_device, fmt_ci, git_commit, guarded_main,  # noqa: E402
                                 mean_ci, parallel_map, per_table_scores, samples_of_chunks, write_results)
from aigen.eval.constructions import best_shannon, corrected, fixed_orders, split_tree  # noqa: E402
from aigen.eval.evaluate import load_records, paired_bootstrap  # noqa: E402
from aigen.graph.grid import FULL, GridSpec, allowed_mask, uniform_sample  # noqa: E402
from aigen.graph.search import search_tables, wrong_rows  # noqa: E402
from aigen.layered import Grid, decode  # noqa: E402
from aigen.model.train import Interrupted, stop_requested  # noqa: E402

BANDS = [(0.0, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1.0), (1.0, 1.0001)]
BAND_NAMES = ["below 60%", "60-70%", "70-80%", "80-90%", "90-100%", "100%"]


def checkpoint():
    if stop_requested():
        raise Interrupted("stop requested between parts")


def compute_per_table(s) -> dict:
    """Compute per table, summed over its starts: wall time, network calls (none), grid states simulated
    exactly, single-wire edits scored, and exact evaluations (states simulated plus edits scored).
    Empty for parts saved before compute was recorded."""
    if "wall_s" not in s:
        return {}
    T = len(s["wall_s"])
    col = lambda k: np.asarray(s[k], float).reshape(T, -1).sum(1) if k in s else np.zeros(T)  # noqa: E731
    out = {"wall_s": col("wall_s"), "net_calls": col("net_calls"), "sim_states": col("sim_states"),
           "gain_candidates": col("gain_candidates")}
    out["exact_evals"] = out["sim_states"] + out["gain_candidates"]
    return out


def model_compute(kind_dir) -> dict:
    """The same per-table compute for a model's saved samples (the K sampled columns, greedy left out)."""
    rec = load_records(kind_dir)
    if "cost_wall_s" not in rec:
        return {}
    K = rec["exact"].shape[1] - 1
    out = {k: np.asarray(rec["cost_" + k], float)[:, :K].sum(1)
           for k in ("wall_s", "net_calls", "sim_states", "gain_candidates")}
    out["exact_evals"] = out["sim_states"] + out["gain_candidates"]
    return out


def random_wiring_wrong(spec, tt, starts, seed, device, batch=256):
    gen = torch.Generator(device=device).manual_seed(seed)
    t = torch.from_numpy(np.repeat(tt.astype(bool), starts, axis=0))
    out = []
    for i in range(0, len(t), batch):
        part = t[i:i + batch].to(device)
        on = torch.ones(len(part), spec.grid.L, spec.grid.W, dtype=torch.bool, device=device)
        x = uniform_sample(allowed_mask(spec, on, FULL, False), gen)
        out.append(wrong_rows(spec, x, on, part).cpu().numpy())
    return np.concatenate(out).reshape(len(tt), starts)


def live_stats(wires, grid):
    """Mean live gates and depth over (T, S, V) wires."""
    T, S = wires.shape[:2]
    size, depth = np.zeros((T, S)), np.zeros((T, S))
    for t in range(T):
        for s in range(S):
            a = decode(wires[t, s], grid)
            size[t, s], depth[t, s] = a.num_gates, a.depth()
    return size, depth


def _split_job(job):
    t, n, d = job
    a = split_tree(t, n, d)
    return a.simulate()[0], a.num_gates, a.depth(), a.gates, a.outputs


def _full_job(job):
    t, n, orders = job
    a, _, _ = best_shannon(t, n, orders)
    if a.simulate()[0] != t:
        raise RuntimeError("the full split does not compute its table")
    return a.num_gates, a.depth(), a.gates, a.outputs


def _correct_job(job):
    """One sample: patch and corrected circuit, and a patch for as many wrong rows placed at random."""
    gates, output, n, target, orders, seed = job
    from aigen.aig import AIG
    s = AIG(n, gates, [output])
    fixed, patch = corrected(s, target, orders)
    if fixed.simulate()[0] != target:
        raise RuntimeError("a corrected circuit does not compute its table")
    R = 1 << n
    e = bin(s.simulate()[0] ^ target).count("1")
    rng = random.Random(seed)
    rnd = 0
    if e:
        mask = sum(1 << r for r in rng.sample(range(R), e))
        rnd = best_shannon(mask, n, orders)[0].num_gates
    return e, patch, rnd, s.num_gates, fixed.gates, fixed.outputs


def abc_sizes(aigs, batch=200):
    out = []
    for i in range(0, len(aigs), batch):
        out += [a.num_gates for a in ABC.optimize(aigs[i:i + batch], "size")]
    return np.array(out)


def cohort_baselines(cfg, parts, name, c, device, log):
    tabs = cohort_tables(name, cfg["data_root"], cfg.get("max_tables"))
    tt, n, best_lit = tabs["tt"], tabs["n"], tabs["best_lit"]
    R, T = 1 << n, len(tt)
    grid = Grid(n, 1, *c["grid"])
    spec = GridSpec.build(grid, device)
    K, seed = c["K"], cfg.get("seed", 0)
    ints = [bits_to_int(tt[i, 0]) for i in range(T)]
    orders = fixed_orders(n, cfg.get("orders", 60))

    cost_keys = ("gain_evals", "gain_candidates", "sim_states", "wall_s")

    def rand():
        t0 = time.time()
        w = random_wiring_wrong(spec, tt, K, seed, device)
        return {"wrong": w, "wall_s": np.full(w.shape, (time.time() - t0) / w.size), "sim_states": np.ones(w.shape)}

    def search():
        s = search_tables(spec, tt, K, seed=seed, device=device, batch=cfg.get("batch", 64), log=log)
        size, depth = live_stats(s["wires"], grid)
        return {"wrong": s["wrong"], "moves": s["moves"], "removed": s["removed"], "size": size, "depth": depth,
                **{k: s[k] for k in cost_keys}}

    def replace():
        limit = min(T, cfg.get("gate_replace_tables", T))
        s = search_tables(spec, tt[:limit], 1, seed=seed + 1, device=device, batch=cfg.get("batch", 64),
                          replace_gates=True, log=log)
        size, depth = live_stats(s["wires"], grid)
        return {"wrong": s["wrong"], "moves": s["moves"], "size": size, "depth": depth,
                **{k: s[k] for k in cost_keys + ("replace_evals",)}}

    res = {"tables": T, "K": K, "n": n}
    log(f"[{name}] random wiring and search")
    r = parts.get(f"random_{name}", rand)
    checkpoint()
    s = parts.get(f"search_{name}", search)
    checkpoint()
    log(f"[{name}] search with gate replacement")
    g = parts.get(f"replace_{name}", replace)
    checkpoint()
    res["random"] = {"scores": per_table_scores(r["wrong"], best_lit, R), "compute": compute_per_table(r)}
    res["search"] = {"scores": per_table_scores(s["wrong"], best_lit, R), "moves": s["moves"].mean(),
                     "removed": s["removed"].mean(), "size": s["size"].mean(), "depth": s["depth"].mean(),
                     "compute": compute_per_table(s)}
    res["replace"] = {"scores": per_table_scores(g["wrong"], best_lit[:len(g["wrong"])], R), "moves": g["moves"].mean(),
                      "size": g["size"].mean(), "depth": g["depth"].mean(), "compute": compute_per_table(g)}
    res["splits"] = {}
    for d in (x for x in (2, 3, 4) if x < n):
        def split():
            out = parallel_map(_split_job, [(t, n, d) for t in ints])
            wrong = np.array([bin(o[0] ^ t).count("1") for o, t in zip(out, ints)])
            tables = np.array([[(o[0] >> r) & 1 for r in range(R)] for o in out], dtype=bool)
            return {"wrong": wrong[:, None], "size": np.array([o[1] for o in out]),
                    "depth": np.array([o[2] for o in out]), "tables": tables}
        sp = parts.get(f"split{d}_{name}", split)
        checkpoint()
        res["splits"][d] = {"scores": per_table_scores(sp["wrong"], best_lit, R), "size": sp["size"].mean(),
                            "depth": sp["depth"].mean()}

    def full():
        from aigen.aig import AIG
        out = parallel_map(_full_job, [(t, n, orders) for t in ints])
        aigs = [AIG(n, o[2], o[3]) for o in out]
        checked = 0
        if ABC.have_abc():
            for i in range(0, T, 200):
                checked += ABC.cec_many(aigs[i:i + 200], ints[i:i + 200])
        return {"size": np.array([o[0] for o in out]), "depth": np.array([o[1] for o in out]),
                "after_abc": abc_sizes(aigs) if ABC.have_abc() else np.full(T, np.nan), "cec": checked}

    log(f"[{name}] full split")
    f = parts.get(f"full_{name}", full)
    checkpoint()
    res["full"] = {"size": f["size"], "depth": f["depth"], "after_abc": f["after_abc"], "cec": int(f["cec"])}
    res["ref_size"] = tabs["data"]["num_gates"][tabs["rows"]].astype(float)
    return tabs, ints, orders, res


def correct_source(cfg, parts, key, kind_dir, n, ints, orders, log):
    """Guaranteed correction of every saved sample. Per sample (T, S) arrays."""
    def work():
        aigs, wrong = samples_of_chunks(kind_dir, n)
        T, S = wrong.shape
        jobs = [(aigs[t][s].gates, aigs[t][s].outputs[0], n, ints[t], orders, t * 1000 + s)
                for t in range(T) for s in range(S)]
        out = parallel_map(_correct_job, jobs)
        fixed = [_as_aig(o, n) for o in out]
        ints_flat = [ints[t] for t in range(T) for _ in range(S)]
        checked = 0
        if ABC.have_abc():
            for i in range(0, len(fixed), 200):
                checked += ABC.cec_many(fixed[i:i + 200], ints_flat[i:i + 200])
        after = abc_sizes(fixed) if ABC.have_abc() else np.full(len(fixed), np.nan)
        arr = lambda k: np.array([o[k] for o in out], dtype=float).reshape(T, S)  # noqa: E731
        return {"wrong": arr(0), "patch": arr(1), "random_patch": arr(2), "sample_gates": arr(3),
                "corrected": np.array([a.num_gates for a in fixed], dtype=float).reshape(T, S),
                "after_abc": after.reshape(T, S), "cec": checked}
    log(f"[correct] {key}")
    return parts.get(f"correct_{key}", work)


def _as_aig(o, n):
    from aigen.aig import AIG
    return AIG(n, o[4], o[5])


def band_of(acc):
    return next((i for i, (a, b) in enumerate(BANDS) if a <= acc < b), 0)


def main():
    cfg_path = os.path.abspath(sys.argv[1])
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    cfg["data_root"] = os.path.join(REPO, cfg.get("data_root", "datasets"))
    run_dir = os.path.join(REPO, "runs", cfg["id"])
    parts = Parts(run_dir)
    device = default_device()
    t0 = time.time()
    log = lambda m: print(f"{time.strftime('%H:%M:%S')} {m}", flush=True)  # noqa: E731
    res = {"id": cfg["id"], "commit": git_commit(), "abc": ABC.have_abc(), "cohorts": {}, "sources": {}, "missing": []}
    lines = [f"# {cfg['id']} results (auto-generated by scripts/search_baselines.py)", "",
             f"Commit `{res['commit']}`. One sample and best of k are kept apart. Search reads the target by design, "
             "as the model's feedback does.", ""]
    if not res["abc"]:
        lines += ["**ABC was not available: sizes after ABC and the independent check are missing.**", ""]
    made = {}
    for name, c in cfg["cohorts"].items():
        tabs, ints, orders, r = cohort_baselines(cfg, parts, name, c, device, log)
        made[name] = (tabs, ints, orders, r)
        res["cohorts"][name] = {"tables": r["tables"], "K": r["K"]}
        R = 1 << r["n"]
        lines += [f"## {name} ({r['tables']} tables, {r['K']} starts per table; best of k uses k = {r['K']})", "",
                  "| no-network method | normalized error | bit accuracy | exact | best-of-k normalized error | "
                  "best-of-k bit accuracy | best-of-k exact | live gates | depth | edits | wall s per table | "
                  "exact evaluations per table |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]

        def row(label, sc, size="", depth="", moves="", compute=None):
            v = {k: float(np.nanmean(sc[k])) for k in sc}
            cm = {k: float(np.mean(x)) for k, x in (compute or {}).items()}
            res["cohorts"][name][label] = {**v, "size": size, "depth": depth, "edits": moves, "compute_per_table": cm}
            f2 = lambda x: f"{x:.2f}" if x != "" else ""  # noqa: E731
            wall = f"{cm['wall_s']:.4f}" if cm else ""
            evals = f"{cm['exact_evals']:.0f}" if cm else ""
            lines.append(f"| {label} | {v['ne']:.4f} | {v['bitacc']:.4f} | {v['exact']:.4f} | {v['ne_best']:.4f} | "
                         f"{v['bitacc_best']:.4f} | {v['exact_any']:.4f} | {f2(size)} | {f2(depth)} | {f2(moves)} | "
                         f"{wall} | {evals} |")

        row("random wiring", r["random"]["scores"], compute=r["random"]["compute"])
        row("single-wire search", r["search"]["scores"], float(r["search"]["size"]), float(r["search"]["depth"]),
            float(r["search"]["moves"]), compute=r["search"]["compute"])
        row("with gate replacement (one start)", r["replace"]["scores"], float(r["replace"]["size"]),
            float(r["replace"]["depth"]), float(r["replace"]["moves"]), compute=r["replace"]["compute"])
        for d, sp in r["splits"].items():
            row(f"split on {d} inputs", sp["scores"], float(sp["size"]), float(sp["depth"]))
        full = r["full"]
        res["cohorts"][name]["full split"] = {"size": float(full["size"].mean()), "depth": float(full["depth"].mean()),
                                              "after_abc": float(np.nanmean(full["after_abc"])), "cec": full["cec"],
                                              "reference": float(r["ref_size"].mean())}
        lines += [f"| full split, best of {cfg.get('orders', 60)} orders | 0 | 1.0000 | 1.0000 | 0 | 1.0000 | 1.0000 | "
                  f"{full['size'].mean():.2f} | {full['depth'].mean():.2f} | | | |", "",
                  f"Full split after ABC's size script: {np.nanmean(full['after_abc']):.2f} gates. Reference: "
                  f"{r['ref_size'].mean():.2f} gates. ABC's independent check confirmed {full['cec']} of {r['tables']}.", ""]
    for name, src in cfg["sources"].items():
        cname = src["cohort"]
        if cname not in made:
            continue
        kind_dir = os.path.join(REPO, src["run_dir"], "arms", src["arm"], "eval", src.get("eval_cohort", cname), "eval")
        if not os.path.isdir(os.path.join(kind_dir, "chunks")):
            res["missing"].append(name)
            lines += [f"## {name}: samples not found under `{src['run_dir']}`", ""]
            continue
        tabs, ints, orders, base = made[cname]
        n, R, best_lit = base["n"], 1 << base["n"], tabs["best_lit"]
        rec = correct_source(cfg, parts, f"{name}_{cname}", kind_dir, n, ints, orders, log)
        checkpoint()
        T = min(len(ints), len(rec["wrong"]))
        sc = per_table_scores(rec["wrong"][:T], best_lit[:T], R)
        sr = {k: v[:T] for k, v in base["search"]["scores"].items()}
        cmp_ = {"one sample, normalized error": paired_bootstrap(sc["ne"], sr["ne"]),
                "best of k, normalized error": paired_bootstrap(sc["ne_best"], sr["ne_best"]),
                "one sample, bit accuracy": paired_bootstrap(sc["bitacc"], sr["bitacc"]),
                "best of k, bit accuracy": paired_bootstrap(sc["bitacc_best"], sr["bitacc_best"]),
                "one sample, exact": paired_bootstrap(sc["exact"], sr["exact"]),
                "best of k, exact": paired_bootstrap(sc["exact_any"], sr["exact_any"])}
        full = base["full"]["size"][:T].astype(float)
        full_abc = base["full"]["after_abc"][:T].astype(float)
        acc = 1 - rec["wrong"][:T] / R
        helps = (rec["after_abc"][:T] <= full[:, None]).astype(float)
        helps_abc = (rec["after_abc"][:T] <= full_abc[:, None]).astype(float)
        credit = {k: bool(cmp_[f"{k}, normalized error"]["diff"] <= -0.05 and cmp_[f"{k}, normalized error"]["hi"] < 0)
                  for k in ("one sample", "best of k")}
        wrong_some = rec["wrong"][:T] > 0
        ratio = rec["patch"][:T][wrong_some].sum() / max(rec["random_patch"][:T][wrong_some].sum(), 1)
        bands = []
        for i, nm in enumerate(BAND_NAMES):
            m = np.vectorize(band_of)(acc) == i
            if m.any():
                bands.append({"band": nm, "samples": int(m.sum()), "patch": float(rec["patch"][:T][m].mean()),
                              "random_patch": float(rec["random_patch"][:T][m].mean()),
                              "after_abc": float(np.nanmean(rec["after_abc"][:T][m])),
                              "share": float(helps[m].mean()), "share_abc": float(helps_abc[m].mean())})
        res["sources"][name] = {"cohort": cname, "comparisons": cmp_, "credit": credit, "bands": bands,
                                "scores": {k: float(np.nanmean(v)) for k, v in sc.items()},
                                "helps": mean_ci(helps.mean(1)), "helps_vs_abc_rebuild": mean_ci(helps_abc.mean(1)),
                                "patch": float(rec["patch"][:T].mean()), "corrected": float(rec["corrected"][:T].mean()),
                                "after_abc": float(np.nanmean(rec["after_abc"][:T])), "patch_vs_random_rows": float(ratio),
                                "rebuild": float(full.mean()), "rebuild_after_abc": float(np.nanmean(full_abc)),
                                "cec": int(rec["cec"]), "samples": int(rec["wrong"][:T].size)}
        s = res["sources"][name]
        mc = model_compute(kind_dir)
        sc_ = base["search"].get("compute") or {}
        s["compute_per_table"] = {"model": {k: float(np.mean(v[:T])) for k, v in mc.items()},
                                  "search": {k: float(np.mean(v[:T])) for k, v in sc_.items()}}
        Km = load_records(kind_dir)["exact"].shape[1] - 1
        s["K"], s["search_starts"] = int(Km), int(base["K"])
        lines += [f"## {name} on {cname}", "",
                  f"Best of k: the model's K = {Km} samples against search's {base['K']} starts.", "",
                  "| model minus search | difference [95% CI] |", "|---|---|"]
        lines += [f"| {k} | {fmt_ci(v)} |" for k, v in cmp_.items()]
        cm_, cs_ = s["compute_per_table"]["model"], s["compute_per_table"]["search"]
        if cm_ and cs_:
            lines += ["", f"Compute per table (equal restarts are not equal compute): model {cm_['wall_s']:.3f} s, "
                          f"{cm_['net_calls']:.0f} network calls, {cm_['exact_evals']:.0f} exact evaluations; search "
                          f"{cs_['wall_s']:.3f} s, 0 network calls, {cs_['exact_evals']:.0f} exact evaluations."]
        else:
            missing = [x for x, c in (("the model's samples", cm_), ("search", cs_)) if not c]
            lines += ["", "Compute per table: not recorded for " + " and ".join(missing)
                      + " (written before compute accounting)."]
        lines += ["", f"Credit for learning over search: one sample {credit['one sample']}, best of k {credit['best of k']}.", "",
                  f"Correction: patch {s['patch']:.2f} gates, sample plus patch plus XOR {s['corrected']:.2f}, after ABC "
                  f"{s['after_abc']:.2f}. Rebuilding by the full split: {s['rebuild']:.2f} gates, or {s['rebuild_after_abc']:.2f} "
                  f"after ABC. Real patches cost {100 * (ratio - 1):+.1f}% against as many wrong rows at random. ABC's "
                  f"independent check confirmed {s['cec']} of {s['samples']}.", "",
                  f"Share of tables' samples no larger than the rebuild after correction and ABC: {fmt_ci(s['helps'], signed=False)}; "
                  f"against the rebuild after ABC too: {fmt_ci(s['helps_vs_abc_rebuild'], signed=False)}.", "",
                  "| bit accuracy of the sample | samples | patch | same wrong rows at random | corrected after ABC | "
                  "no larger than rebuild | no larger than rebuild after ABC |", "|---|---|---|---|---|---|---|"]
        lines += [f"| {b['band']} | {b['samples']} | {b['patch']:.2f} | {b['random_patch']:.2f} | {b['after_abc']:.2f} | "
                  f"{b['share']:.3f} | {b['share_abc']:.3f} |" for b in bands]
        lines.append("")
    write_results(cfg_path, res, lines)
    log(f"[done] {time.time() - t0:.0f} s; missing: {res['missing']}")


if __name__ == "__main__":
    guarded_main(main)
