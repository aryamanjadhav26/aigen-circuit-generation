#!/usr/bin/env python
"""E104: ABC's ``&deepsyn`` started from a decomposition circuit instead of the PLA (no training, CPU).

    python scripts/deepsyn_start.py experiments/E104_deepsyn_from_decomposition/config.yaml

For every table of each cohort (C-B6-val, C-B7-val, C-B8-val), each *start* of the config gives one exact circuit:

* ``pla``: no circuit; ABC reads the fully specified PLA, exactly as in E101 (``strash`` of the PLA);
* ``abc``: an ABC script run on the PLA (the GraphBench ``size`` recipe = the dataset circuit's recipe);
* ``decompose``: E102's decomposition search (``aigen.decompose``), e.g. the beam of 4 with care-row reuse.

Then ``&deepsyn -T <s>`` runs on each start for every time limit of the config. Per table and arm (start, limit):
live gates, depth, and seconds = the start's own seconds + ABC's (wall time of a batch in one ABC process divided by
the batch size, batches one per core, as in E101). Every circuit is checked by exact simulation. The ``pla`` arms rerun
E101's ``deepsyn`` scripts in this job, so all arms share one machine and load (``&deepsyn`` stops on a time limit,
so its result depends on the CPU); their difference from E101's stored numbers is reported as a reproducibility check.

Each arm is placed on E101's ABC frontier (every script, and matched time). Primary contrast (README §4): beam-of-4
start minus PLA start at 20 s, circuits as returned by ABC.
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import yaml

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from aigen import abc as ABC  # noqa: E402
from aigen.data.store import aigs_to_arrays, bits_to_int  # noqa: E402
from aigen.eval import cohorts as C  # noqa: E402
from aigen.eval import frontier as FR  # noqa: E402
from aigen.eval.analysis import (Parts, cohort_tables, fmt_ci, git_commit, guarded_main, mean_ci,  # noqa: E402
                                 parallel_map, write_results)
from aigen.eval.evaluate import paired_bootstrap  # noqa: E402

import abc_frontier as AF  # noqa: E402
import decomp_headroom as DH  # noqa: E402


def deepsyn_body(secs: int) -> str:
    """E101's command line for ``&deepsyn`` (``strash`` is a no-op on an AIG read from file)."""
    return f"strash; &get -n; &deepsyn -T {secs}; &put"


def _start_job(job):
    """[(circuit, seconds)] for one start on one batch of tables."""
    n, spec, tables = job
    if spec["kind"] == "abc":
        t0 = time.perf_counter()
        aigs = [a.prune() for a in ABC.synthesize([[t] for t in tables], n, spec["script"])]
        secs = (time.perf_counter() - t0) / len(tables)
        return [(a, secs) for a in aigs]
    if spec["kind"] == "decompose":
        leaf = DH.leaf_fn()
        return [DH.build_one(t, n, spec, leaf)[:2] for t in tables]
    raise ValueError(f"unknown start kind {spec['kind']}")


def start_cohort(cfg, parts, name, spec, tabs, ints, cohort, limit, log):
    """Start circuits of one cohort: list of (gates, output literal), gates and seconds per table."""
    n, T = tabs["n"], len(ints)
    idx = AF.batches(T, cfg.get("chunk", 10))
    digest = C.cohort_table_digest(tabs["data"], tabs["rows"])

    def make():
        got = parallel_map(_start_job, [(n, spec, [ints[p] for p in rows]) for rows in idx], chunksize=1, log=log,
                           label=f"[{cohort}/start {name}] ")
        flat = [x for part in got for x in part]
        for (a, _), t in zip(flat, ints):
            if a.simulate() != [t]:
                raise RuntimeError(f"start {name} built a wrong circuit")
        return {**aigs_to_arrays([a for a, _ in flat]), "secs": np.array([s for _, s in flat])}

    z = parts.get(f"start_{cohort}_{limit}_{name}", make, bind={"start": spec, "tables_digest": digest,
                                                                "code": "decompose-v1"})
    circs = [(z["gates"][p, :z["num_gates"][p]].tolist(), int(z["outs"][p, 0])) for p in range(T)]
    return circs, z["num_gates"].astype(float), z["depth"].astype(float), z["secs"].astype(float)


def arm_cohort(cfg, parts, start, spec, secs_limit, start_data, tabs, ints, cohort, limit, log):
    """``&deepsyn -T secs_limit`` on one start: {gates, depth, secs, ok} per table, and ABC's error messages."""
    n, T = tabs["n"], len(ints)
    idx = AF.batches(T, cfg.get("chunk", 10))
    body = deepsyn_body(secs_limit)
    timeout = (secs_limit + cfg.get("timeout_per_table", 120)) * len(idx[0])
    digest = C.cohort_table_digest(tabs["data"], tabs["rows"])

    def make():
        if spec["kind"] == "pla":
            jobs = [(k, body, n, [ints[p] for p in rows], timeout) for k, rows in enumerate(idx)]
            arr, e = AF.run_batches(AF._synth_job, jobs, idx, T, log, f"[{cohort}/{start}@{secs_limit}] ")
        else:
            circs = start_data[0]
            jobs = [(k, body, n, [circs[p] for p in rows], [ints[p] for p in rows], timeout)
                    for k, rows in enumerate(idx)]
            arr, e = AF.run_batches(AF._opt_job, jobs, idx, T, log, f"[{cohort}/{start}@{secs_limit}] ")
        return {**arr, "errors": np.array(json.dumps(e))}

    z = parts.get(f"deepsyn_{cohort}_{limit}_{start}_{secs_limit}", make,
                  bind={"start": spec, "script": body, "chunk": cfg.get("chunk", 10), "tables_digest": digest})
    ok = z["ok"].astype(bool)
    start_secs = np.zeros(T) if start_data is None else start_data[3]
    return {"gates": np.where(ok, z["gates"], np.nan), "depth": np.where(ok, z["depth"], np.nan),
            "secs": np.where(ok, z["secs"] + start_secs, np.nan), "ok": ok,
            "errors": json.loads(str(z["errors"]))}


def summarize(cfg, cohort, n, starts, arms, abc):
    out = {"cohort": cohort, "n": n, "tables": len(next(iter(arms.values()))["gates"]), "starts": {}, "arms": {},
           "contrasts": {}, "frontier": {}, "e101": {}}
    fs = FR.abc_frontier_stats(abc) if abc is not None else None
    for name, s in starts.items():
        if s is not None:
            out["starts"][name] = {"gates": mean_ci(s[1]), "depth": float(s[2].mean()), "secs": float(s[3].mean())}
    for name, v in arms.items():
        ok = v["ok"]
        row = {"tables": int(ok.sum()), "gates": mean_ci(v["gates"][ok]) if ok.any() else None,
               "depth": float(np.nanmean(v["depth"])) if ok.any() else None,
               "secs": float(np.nanmean(v["secs"])) if ok.any() else None, "errors": v["errors"][:3]}
        st = starts[v["start"]]
        if st is not None:                       # did deepsyn return more gates than its start?
            row["worse_than_start"] = float(np.nanmean(np.where(ok, v["gates"] > st[1], np.nan)))
        if fs is not None:
            row["minus_fewest_abc"] = mean_ci((v["gates"] - fs["min_gates"])[ok])
            row["below_fewest_abc"] = float(np.nanmean(np.where(ok, v["gates"] < fs["min_gates"], np.nan)))
        out["arms"][name] = row
        if abc is not None and v["start"] == "pla" and f"deepsyn{v['secs_limit']}" in abc:
            e = abc[f"deepsyn{v['secs_limit']}"]
            out["e101"][name] = paired_bootstrap(v["gates"], np.where(e["ok"], e["gates"], np.nan))
    for a, b in cfg["contrasts"]:
        if a in arms and b in arms:
            d = paired_bootstrap(arms[a]["gates"], arms[b]["gates"])
            d["relative"] = float(d["diff"] / np.nanmean(arms[b]["gates"]))
            out["contrasts"][f"{a} - {b}"] = d
    a, b = cfg["primary"]
    d = out["contrasts"].get(f"{a} - {b}")
    if d is not None:
        need = max(cfg["primary_min_gates"], cfg["primary_min_share"] * float(np.nanmean(arms[b]["gates"])))
        out["primary"] = {"diff": d["diff"], "hi": d["hi"], "needed": -need,
                          "meets": bool(d["diff"] <= -need and d["hi"] < 0)}
    if abc is not None:
        for name, v in arms.items():
            for label, budget in (("all", None), ("matched", "matched")):
                sc = FR.score(v["gates"], v["depth"], v["secs"], abc, budget)
                out["frontier"][f"{name} ({label})"] = {
                    k: (mean_ci(x[np.isfinite(x)]) if np.isfinite(x).any() else None) for k, x in sc.items()}
    return out


def report(r):
    f = lambda c, d=2: "—" if c is None else fmt_ci(c, d, False)  # noqa: E731
    g = lambda c, d=2: "—" if c is None else fmt_ci(c, d)  # noqa: E731
    L = [f"## {r['cohort']} ({r['n']} inputs, {r['tables']} tables)", "",
         "| start circuit | gates | depth | seconds |", "|---|---|---|---|"]
    for name, s in r["starts"].items():
        L.append(f"| {name} | {f(s['gates'])} | {s['depth']:.2f} | {s['secs']:.3f} |")
    L += ["", "| arm (start @ deepsyn seconds) | tables | gates | depth | seconds (start + ABC) | minus ABC's fewest "
              "(E101) | below ABC's fewest | more gates than its start |", "|---|---|---|---|---|---|---|---|"]
    for name, v in r["arms"].items():
        if v["gates"] is None:
            L.append(f"| {name} | 0 | — | — | — | — | — | — |")
            continue
        L.append(f"| {name} | {v['tables']} | {f(v['gates'])} | {v['depth']:.2f} | {v['secs']:.3f} "
                 f"| {g(v.get('minus_fewest_abc'))} | {v.get('below_fewest_abc', float('nan')):.3f} "
                 f"| {v.get('worse_than_start', float('nan')):.3f} |")
    if r["e101"]:
        L += ["", "Reproducibility of the PLA start (this job minus E101's stored `deepsyn` result, gates): " +
              "; ".join(f"{k} {g(d)}" for k, d in r["e101"].items()) + "."]
    L += ["", "| contrast (gates) | difference [95% CI] | relative |", "|---|---|---|"]
    for k, d in r["contrasts"].items():
        L.append(f"| {k} | {g(d)} | {d['relative']:+.3f} |")
    if "primary" in r:
        p = r["primary"]
        L += ["", f"**Primary contrast: {p['diff']:+.2f} gates (upper bound {p['hi']:+.2f}); needs ≤ {p['needed']:.2f} "
                  f"with the upper bound below 0: {'met' if p['meets'] else 'not met'}.**"]
    if r["frontier"]:
        L += ["", "Placement on E101's ABC frontier (matched = ABC scripts no slower than the arm, start included):", "",
              "| arm (budget) | dominated | size gap | depth gap | beyond on size | hypervolume gain |",
              "|---|---|---|---|---|---|"]
        for k, s in r["frontier"].items():
            L.append(f"| {k} | {f(s['dominated'], 3)} | {g(s['size_gap'])} | {g(s['depth_gap'])} "
                     f"| {f(s['beyond_size'], 3)} | {g(s['hv_gain'], 3)} |")
    else:
        L += ["", "E101's frontier file is missing: no frontier placement."]
    return L + [""]


def main():
    cfg_path = os.path.abspath(sys.argv[1])
    with open(cfg_path) as fh:
        cfg = yaml.safe_load(fh)
    cfg["data_root"] = os.path.join(REPO, cfg.get("data_root", "datasets"))
    parts = Parts(os.path.join(REPO, "runs", cfg["id"]))
    log = lambda m: print(f"{time.strftime('%H:%M:%S')} {m}", flush=True)  # noqa: E731
    t0 = time.time()
    if any(s["kind"] == "decompose" for s in cfg["starts"].values()):
        DH.leaf_fn()                                     # build the library once; forked workers inherit it
    res = {"id": cfg["id"], "commit": git_commit(), "abc": ABC.abc_bin(), "cohorts": {}, "missing": []}
    lines = [f"# {cfg['id']} results (auto-generated by scripts/deepsyn_start.py)", "",
             f"Commit `{res['commit']}`. `&deepsyn -T s` on each start circuit; every circuit checked by exact "
             "simulation. Seconds = the start's own (single-core Python for decompositions) + ABC's, per table, from "
             f"batches of {cfg.get('chunk', 10)} tables in one ABC process, one batch per core.", ""]
    for cohort, limit in cfg["cohorts"].items():
        src = os.path.join(cfg["data_root"], C.COHORTS[cohort][0])
        if not os.path.exists(src):
            res["missing"].append(cohort)
            lines += [f"## {cohort}: data not found at `{src}`", ""]
            continue
        tabs = cohort_tables(cohort, cfg["data_root"], limit)
        ints = [bits_to_int(tabs["tt"][p, 0]) for p in range(len(tabs["tt"]))]
        starts = {name: (None if spec["kind"] == "pla" else
                         start_cohort(cfg, parts, name, spec, tabs, ints, cohort, limit, log))
                  for name, spec in cfg["starts"].items()}
        arms = {}
        for secs_limit in cfg["deepsyn_secs"]:
            for name, spec in cfg["starts"].items():
                v = arm_cohort(cfg, parts, name, spec, secs_limit, starts[name], tabs, ints, cohort, limit, log)
                arms[f"{name}@{secs_limit}"] = {**v, "start": name, "secs_limit": secs_limit}
        abc = AF.load_frontier(os.path.join(REPO, "runs", cfg["frontier_run"]), cohort, limit)
        if abc is None:
            res["missing"].append(f"frontier {cohort}")
        r = summarize(cfg, cohort, tabs["n"], starts, arms, abc)
        res["cohorts"][cohort] = r
        lines += report(r)
    met = {c: r["primary"]["meets"] for c, r in res["cohorts"].items() if "primary" in r}
    verdict = bool(met.get(cfg["primary_required"]))
    res["decisions"] = {"primary_met": met, "decomposition_start_beats_abc": verdict}
    lines += [f"**Decision (README §4): a decomposition start beats ABC's own best at equal ABC time = {verdict}** "
              f"(met per cohort: {met}; needs {cfg['primary_required']}).", ""]
    write_results(cfg_path, res, lines)
    log(f"[done] {time.time() - t0:.0f} s; missing: {res['missing']}")


if __name__ == "__main__":
    guarded_main(main)
