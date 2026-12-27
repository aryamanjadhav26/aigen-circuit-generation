#!/usr/bin/env python
"""E102 and E103: headroom of decomposition choices (no training, CPU).

    python scripts/decomp_headroom.py experiments/E102_decomposition_headroom/config.yaml [--build-only]
    python scripts/decomp_headroom.py experiments/E103_wider_beam/config.yaml

E103 reuses this script with wider beams and a depth-first search key (arm field ``key``), depth contrasts
(``depth_contrasts``) and its own decision name (``decision_key``).

For every table of each cohort (C-B6-val, C-B7-val, C-B8-val) each arm of the config builds one exact circuit
(``aigen.decompose``): the fixed rule with exact-table reuse, the fixed rule with care-row reuse, greedy choices
(beam of 1) with and without care-row reuse, and a beam of 4 with care-row reuse; plus the earlier fixed
constructions (split to 4-input library leaves, full split on one order). Per table and arm: live gates, depth,
single-core seconds, plans scored. Every circuit is checked by exact simulation; a sample is also checked by ABC's
equivalence check (independent of our simulator). Then each circuit gets the clean-up script (ABC ``resyn2``) and is
placed on E101's ABC frontier, as built and after clean-up, at every ABC budget and at matched time.

Primary contrast (pre-registered, README §4): beam of 4 minus the fixed rule, both with care-row reuse, circuits as
built. With ``--build-only`` the circuits are built and cached and nothing is reported (E101 may still be running).
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import yaml

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from aigen import abc as ABC  # noqa: E402
from aigen.aig import AIG  # noqa: E402
from aigen.blocks import library_split  # noqa: E402
from aigen.data.store import aigs_to_arrays, bits_to_int, row_aig  # noqa: E402
from aigen.decompose import Decomposer, search  # noqa: E402
from aigen.eval import cohorts as C  # noqa: E402
from aigen.eval import frontier as FR  # noqa: E402
from aigen.eval.analysis import (Parts, cohort_tables, fmt_ci, git_commit, guarded_main, mean_ci,  # noqa: E402
                                 parallel_map, write_results)
from aigen.eval.constructions import shannon_aig  # noqa: E402
from aigen.eval.evaluate import paired_bootstrap  # noqa: E402

_LIB: dict = {}


def leaf_fn():
    """Cached library circuit per 4-input table, in this process."""
    from prepare_leaf_refs import build_library, leaf_circuit
    if "lib" not in _LIB:
        _LIB["lib"] = build_library()
    if "cache" not in _LIB:
        _LIB["cache"] = {}
    lib, cache = _LIB["lib"], _LIB["cache"]

    def leaf(g: int) -> AIG:
        if g not in cache:
            cache[g] = leaf_circuit(g, lib)
        return cache[g]
    return leaf


def build_one(t: int, n: int, arm: dict, leaf) -> tuple:
    """(circuit, seconds, plans scored) of one arm on one table."""
    t0 = time.perf_counter()
    kind = arm["kind"]
    if kind == "library":
        from prepare_leaf_refs import leaf_circuit
        a, plans = library_split(t, n, _LIB["lib"], leaf_circuit), 1
    elif kind == "shannon":
        a, plans = shannon_aig(t, n, tuple(range(n - 1, -1, -1))), 1
    elif kind == "decompose":
        r, plans = search(Decomposer(n, leaf, bool(arm["care"])), t, int(arm["width"]), arm.get("key", "gates"))
        a = r.aig
    else:
        raise ValueError(f"unknown arm kind {kind}")
    secs = time.perf_counter() - t0
    if a.simulate() != [t]:
        raise RuntimeError(f"arm {arm} built a wrong circuit")
    return a, secs, plans


def _build_job(job):
    n, arm, tables = job
    leaf = leaf_fn()
    return [build_one(t, n, arm, leaf) for t in tables]


def _clean_job(job):
    k, body, n, circs, tables = job
    aigs = [AIG(n, [tuple(int(x) for x in g) for g in gs], [int(o)]) for gs, o in circs]
    t0 = time.perf_counter()
    out = [a.prune() for a in ABC.optimize(aigs, body)]
    secs = (time.perf_counter() - t0) / len(aigs)
    for a, t in zip(out, tables):
        if a.simulate() != [t]:
            raise RuntimeError("an ABC clean-up changed a circuit's function")
    return k, [a.num_gates for a in out], [a.depth() for a in out], secs


def arm_cohort(cfg, parts, name, arm, tabs, ints, cohort, limit, log):
    n, T = tabs["n"], len(ints)
    chunk = cfg.get("chunk", 5)
    idx = [list(range(s, min(T, s + chunk))) for s in range(0, T, chunk)]
    digest = C.cohort_table_digest(tabs["data"], tabs["rows"])

    def build():
        got = parallel_map(_build_job, [(n, arm, [ints[p] for p in rows]) for rows in idx], chunksize=1, log=log,
                           label=f"[{cohort}/{name}] ")
        flat = [x for part in got for x in part]
        arr = aigs_to_arrays([a for a, _, _ in flat])
        return {**arr, "secs": np.array([s for _, s, _ in flat]), "plans": np.array([p for _, _, p in flat])}

    z = parts.get(f"build_{cohort}_{limit}_{name}", build, bind={"arm": arm, "tables_digest": digest,
                                                                  "code": "decompose-v1"})
    circs = [(z["gates"][p, :z["num_gates"][p]].tolist(), int(z["outs"][p, 0])) for p in range(T)]
    body = ABC.SCRIPTS.get(cfg["cleanup"], cfg["cleanup"])

    def clean():
        jobs = [(k, body, n, [circs[p] for p in rows], [ints[p] for p in rows]) for k, rows in enumerate(idx)]
        G, D, S = np.zeros(T), np.zeros(T), np.zeros(T)
        for k, g, d, s in parallel_map(_clean_job, jobs, chunksize=1, log=log, label=f"[{cohort}/{name}+clean] "):
            G[idx[k]], D[idx[k]], S[idx[k]] = g, d, s
        # independent check of our own circuits by ABC's equivalence check on a fixed sample
        rng = np.random.default_rng(0)
        pick = rng.choice(T, size=max(1, int(round(cfg.get("cec_share", 0.02) * T))), replace=False)
        sample = [AIG(n, [tuple(g) for g in circs[p][0]], [circs[p][1]]) for p in pick]
        eq = ABC.cec_many(sample, [ints[p] for p in pick])
        return {"clean_gates": G, "clean_depth": D, "clean_secs": S, "cec_checked": np.int64(len(pick)),
                "cec_equal": np.int64(eq)}

    c = parts.get(f"clean_{cohort}_{limit}_{name}_{cfg['cleanup']}", clean, bind={"cleanup": body,
                                                                                  "build": f"{name}:{digest}"})
    return {"raw": {"gates": z["num_gates"].astype(float), "depth": z["depth"].astype(float), "secs": z["secs"]},
            "clean": {"gates": c["clean_gates"], "depth": c["clean_depth"], "secs": z["secs"] + c["clean_secs"]},
            "plans": z["plans"], "cec": (int(c["cec_checked"]), int(c["cec_equal"]))}


def summarize(cfg, cohort, n, arms, dataset, abc):
    out = {"cohort": cohort, "n": n, "tables": len(dataset["gates"]), "arms": {}, "contrasts": {}, "frontier": {}}
    for name, v in arms.items():
        out["arms"][name] = {"gates": mean_ci(v["raw"]["gates"]), "depth": float(v["raw"]["depth"].mean()),
                             "clean_gates": mean_ci(v["clean"]["gates"]), "clean_depth": float(v["clean"]["depth"].mean()),
                             "secs": float(v["raw"]["secs"].mean()), "secs_clean": float(v["clean"]["secs"].mean()),
                             "plans": float(v["plans"].mean()), "cec": list(v["cec"])}
    out["arms"]["dataset"] = {"gates": mean_ci(dataset["gates"]), "depth": float(dataset["depth"].mean())}
    for a, b in cfg["contrasts"]:
        for form in ("raw", "clean"):
            if a in arms and (b in arms or b == "dataset"):
                ga = arms[a][form]["gates"]
                gb = dataset["gates"] if b == "dataset" else arms[b][form]["gates"]
                d = paired_bootstrap(ga, gb)
                d["relative"] = float(d["diff"] / gb.mean())
                out["contrasts"][f"{a} - {b} ({form})"] = d
    out["depth_contrasts"] = {}
    for a, b in cfg.get("depth_contrasts", []):
        for form in ("raw", "clean"):
            if a in arms and b in arms:
                db = arms[b][form]["depth"]
                d = paired_bootstrap(arms[a][form]["depth"], db)
                d["relative"] = float(d["diff"] / db.mean())
                out["depth_contrasts"][f"{a} - {b} ({form})"] = d
    p = cfg["primary"]
    d = out["contrasts"].get(f"{p[0]} - {p[1]} (raw)")
    if d is not None:
        need = max(cfg["primary_min_gates"], cfg["primary_min_share"] * arms[p[1]]["raw"]["gates"].mean())
        out["primary"] = {"diff": d["diff"], "hi": d["hi"], "needed": -need,
                          "meets": bool(d["diff"] <= -need and d["hi"] < 0)}
    if abc is not None:
        for name, v in arms.items():
            for form in ("raw", "clean"):
                for label, budget in (("all", None), ("matched", "matched")):
                    sc = FR.score(v[form]["gates"], v[form]["depth"], v[form]["secs"], abc, budget)
                    out["frontier"][f"{name} ({form}, {label})"] = {
                        k: (mean_ci(x[np.isfinite(x)]) if np.isfinite(x).any() else None) for k, x in sc.items()}
    return out


def report(r):
    f = lambda c, d=2: "—" if c is None else fmt_ci(c, d, False)  # noqa: E731
    g = lambda c, d=2: "—" if c is None else fmt_ci(c, d)  # noqa: E731
    L = [f"## {r['cohort']} ({r['n']} inputs, {r['tables']} tables)", "",
         "| construction | gates as built | depth | gates after clean-up | depth | seconds (build / with clean-up) "
         "| plans scored | ABC equivalence check |", "|---|---|---|---|---|---|---|---|"]
    for name, v in r["arms"].items():
        if name == "dataset":
            L.append(f"| dataset circuit | {f(v['gates'])} | {v['depth']:.2f} | | | | | |")
            continue
        L.append(f"| {name} | {f(v['gates'])} | {v['depth']:.2f} | {f(v['clean_gates'])} | {v['clean_depth']:.2f} "
                 f"| {v['secs']:.3f} / {v['secs_clean']:.3f} | {v['plans']:.1f} | {v['cec'][1]}/{v['cec'][0]} |")
    L += ["", "| contrast (gates) | difference [95% CI] | relative |", "|---|---|---|"]
    for k, d in r["contrasts"].items():
        L.append(f"| {k} | {g(d)} | {d['relative']:+.3f} |")
    if r.get("depth_contrasts"):
        L += ["", "| contrast (depth) | difference [95% CI] | relative |", "|---|---|---|"]
        for k, d in r["depth_contrasts"].items():
            L.append(f"| {k} | {g(d)} | {d['relative']:+.3f} |")
    if "primary" in r:
        p = r["primary"]
        L += ["", f"**Primary contrast: {p['diff']:+.2f} gates (upper bound {p['hi']:+.2f}); needs ≤ {p['needed']:.2f} "
                  f"with the upper bound below 0: {'met' if p['meets'] else 'not met'}.**"]
    if r["frontier"]:
        L += ["", "Placement on E101's ABC frontier (size gap: gates minus ABC's fewest at no greater depth; depth gap: "
                  "depth minus ABC's least at no more gates; matched = ABC scripts no slower than the construction):", "",
              "| construction (form, budget) | dominated | size gap | depth gap | beyond on depth | hypervolume gain |",
              "|---|---|---|---|---|---|"]
        for k, s in r["frontier"].items():
            L.append(f"| {k} | {f(s['dominated'], 3)} | {g(s['size_gap'])} | {g(s['depth_gap'])} "
                     f"| {f(s['beyond_depth'], 3)} | {g(s['hv_gain'], 3)} |")
    else:
        L += ["", "E101's frontier file is missing: no frontier placement."]
    return L + [""]


def main():
    cfg_path = os.path.abspath(sys.argv[1])
    build_only = "--build-only" in sys.argv
    with open(cfg_path) as fh:
        cfg = yaml.safe_load(fh)
    cfg["data_root"] = os.path.join(REPO, cfg.get("data_root", "datasets"))
    parts = Parts(os.path.join(REPO, "runs", cfg["id"]))
    log = lambda m: print(f"{time.strftime('%H:%M:%S')} {m}", flush=True)  # noqa: E731
    t0 = time.time()
    leaf_fn()                                            # build the library once; forked workers inherit it
    from abc_frontier import load_frontier
    res = {"id": cfg["id"], "commit": git_commit(), "cohorts": {}, "missing": [], "decisions": {}}
    lines = [f"# {cfg['id']} results (auto-generated by scripts/decomp_headroom.py)", "",
             f"Commit `{res['commit']}`. Exact constructions, no training; seconds are single-core Python (ABC's are "
             "C), so matched-time placement favours ABC.", ""]
    for cohort, limit in cfg["cohorts"].items():
        src = os.path.join(cfg["data_root"], C.COHORTS[cohort][0])
        if not os.path.exists(src):
            res["missing"].append(cohort)
            lines += [f"## {cohort}: data not found at `{src}`", ""]
            continue
        tabs = cohort_tables(cohort, cfg["data_root"], limit)
        ints = [bits_to_int(tabs["tt"][p, 0]) for p in range(len(tabs["tt"]))]
        arms = {name: arm_cohort(cfg, parts, name, arm, tabs, ints, cohort, limit, log)
                for name, arm in cfg["arms"].items()}
        if build_only:
            continue
        refs = [row_aig(tabs["data"], int(r)).prune() for r in tabs["rows"]]
        dataset = {"gates": np.array([a.num_gates for a in refs], float), "depth": np.array([a.depth() for a in refs], float)}
        abc = load_frontier(os.path.join(REPO, "runs", cfg["frontier_run"]), cohort, limit)
        if abc is None:
            res["missing"].append(f"frontier {cohort}")
        r = summarize(cfg, cohort, tabs["n"], arms, dataset, abc)
        res["cohorts"][cohort] = r
        lines += report(r)
    if build_only:
        log(f"[done] built in {time.time() - t0:.0f} s; run without --build-only for the report")
        return
    met = {c: r["primary"]["meets"] for c, r in res["cohorts"].items() if "primary" in r}
    big = cfg["primary_required"]
    others = [c for c in met if c != big]
    verdict = bool(met.get(big)) and any(met[c] for c in others)
    dkey = cfg.get("decision_key", "choices_worth_learning")
    res["decisions"] = {"primary_met": met, dkey: verdict}
    lines += [f"**Decision (README §4): {dkey.replace('_', ' ')} = {verdict}** (met per cohort: {met}; needs {big} and "
              "at least one other).", ""]
    write_results(cfg_path, res, lines)
    log(f"[done] {time.time() - t0:.0f} s; missing: {res['missing']}")


if __name__ == "__main__":
    guarded_main(main)
