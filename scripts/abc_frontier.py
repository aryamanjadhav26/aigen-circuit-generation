#!/usr/bin/env python
"""E101: ABC's size–depth frontier on the fixed cohorts (no training, CPU).

    python scripts/abc_frontier.py experiments/E101_abc_frontier/config.yaml

For every table of each cohort (C-B6-val, C-B7-val, C-B8-val) every ABC script of the config synthesizes a circuit
from the fully specified PLA; each result is checked by exact simulation (``aigen.abc.synthesize``). Per table and
script: live AND gates, depth, and seconds (the wall time of a batch of ``chunk`` tables in one ABC process, divided
by the batch size; batches run in parallel, one per core). A script that fails on a batch is recorded as missing for
those tables, with ABC's message, and does not stop the rest.

The dataset circuit (our current reference) is placed on that frontier, as is, and after the config's clean-up script
(ABC ``resyn2``), at every ABC budget and at fixed budgets (``aigen.eval.frontier``).

Writes per cohort ``runs/E101/frontier_<cohort>_<limit>.npz`` (``<script>__gates``, ``__depth``, ``__secs``,
``__ok``), which E102 and later experiments read, and the report to the experiment's ``results/``.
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

from aigen import abc as ABC  # noqa: E402
from aigen.aig import AIG  # noqa: E402
from aigen.data.store import bits_to_int, row_aig  # noqa: E402
from aigen.eval import cohorts as C  # noqa: E402
from aigen.eval import frontier as FR  # noqa: E402
from aigen.eval.analysis import (Parts, cohort_tables, fmt_ci, git_commit, guarded_main, mean_ci,  # noqa: E402
                                 parallel_map, write_results)


def _synth_job(job):
    """(index of the batch, gates, depth, seconds per table, error) for one script on one batch of tables."""
    k, body, n, tables, timeout = job
    t0 = time.perf_counter()
    try:
        aigs = [a.prune() for a in ABC.synthesize([[t] for t in tables], n, body, timeout=timeout)]
    except Exception as e:                                   # noqa: BLE001  (ABC error or timeout: record, go on)
        return k, None, None, None, f"{type(e).__name__}: {str(e)[-400:]}"
    secs = (time.perf_counter() - t0) / len(tables)
    return k, [a.num_gates for a in aigs], [a.depth() for a in aigs], secs, ""


def _opt_job(job):
    """Clean-up of existing circuits: (index of the batch, gates, depth, seconds per circuit, error)."""
    k, body, n, circs, tables, timeout = job
    aigs = [AIG(n, [tuple(g) for g in gs], [o]) for gs, o in circs]
    t0 = time.perf_counter()
    try:
        out = [a.prune() for a in ABC.optimize(aigs, body, timeout=timeout)]
    except Exception as e:                                   # noqa: BLE001
        return k, None, None, None, f"{type(e).__name__}: {str(e)[-400:]}"
    secs = (time.perf_counter() - t0) / len(aigs)
    for a, t in zip(out, tables):
        if a.simulate() != [t]:
            raise RuntimeError("an ABC clean-up changed a circuit's function")
    return k, [a.num_gates for a in out], [a.depth() for a in out], secs, ""


def batches(T: int, chunk: int):
    return [list(range(s, min(T, s + chunk))) for s in range(0, T, chunk)]


def run_batches(fn, jobs, idx, T, log, label):
    """Run batch jobs in parallel; scatter into (T,) arrays gates, depth, secs, ok; collect errors."""
    G, D, S, ok = np.zeros(T), np.zeros(T), np.zeros(T), np.zeros(T, dtype=bool)
    errors = []
    for k, g, d, s, err in parallel_map(fn, jobs, chunksize=1, log=log, label=label):
        rows = idx[k]
        if err:
            errors.append(f"rows {rows[0]}-{rows[-1]}: {err}")
            continue
        G[rows], D[rows], S[rows], ok[rows] = g, d, s, True
    return {"gates": G, "depth": D, "secs": S, "ok": ok}, errors


def abc_cohort(cfg, parts, cohort, limit, log):
    """{script: {gates, depth, secs, ok}} for one cohort, and the error messages per script."""
    tabs = cohort_tables(cohort, cfg["data_root"], limit)
    n, T = tabs["n"], len(tabs["tt"])
    ints = [bits_to_int(tabs["tt"][p, 0]) for p in range(T)]
    idx = batches(T, cfg.get("chunk", 10))
    res, errs = {}, {}
    for script, body in cfg["scripts"].items():
        timeout = cfg.get("timeout_per_table", 120) * len(idx[0])

        def make(script=script, body=body):
            jobs = [(k, body, n, [ints[p] for p in rows], timeout) for k, rows in enumerate(idx)]
            arr, e = run_batches(_synth_job, jobs, idx, T, log, f"[{cohort}/{script}] ")
            return {**arr, "errors": np.array(json.dumps(e))}

        bind = {"script": body, "chunk": cfg.get("chunk", 10), "tables_digest": C.cohort_table_digest(tabs["data"],
                                                                                                      tabs["rows"])}
        z = parts.get(f"abc_{cohort}_{limit}_{script}", make, bind=bind)
        res[script] = {k: z[k] for k in ("gates", "depth", "secs", "ok")}
        errs[script] = json.loads(str(z["errors"]))
        log(f"[{cohort}/{script}] gates {res[script]['gates'][res[script]['ok']].mean():.2f}, "
            f"depth {res[script]['depth'][res[script]['ok']].mean():.2f}, "
            f"{res[script]['secs'][res[script]['ok']].mean():.3f} s per table, missing {int((~res[script]['ok']).sum())}")
    return tabs, ints, res, errs


def dataset_cohort(cfg, parts, tabs, ints, cohort, limit, log):
    """The dataset circuit as is and after the clean-up script: gates, depth, seconds (0 for the circuit as is)."""
    n, T = tabs["n"], len(ints)
    refs = [row_aig(tabs["data"], int(r)).prune() for r in tabs["rows"]]
    for a, t in zip(refs, ints):
        if a.simulate() != [t]:
            raise RuntimeError("a dataset circuit does not compute its table")
    body = cfg["scripts"].get(cfg["cleanup"], cfg["cleanup"])
    idx = batches(T, cfg.get("chunk", 10))

    def make():
        jobs = [(k, body, n, [(refs[p].gates, refs[p].outputs[0]) for p in rows], [ints[p] for p in rows],
                 cfg.get("timeout_per_table", 120) * len(rows)) for k, rows in enumerate(idx)]
        arr, e = run_batches(_opt_job, jobs, idx, T, log, f"[{cohort}/dataset+{cfg['cleanup']}] ")
        return {**{f"clean_{k}": v for k, v in arr.items()}, "errors": np.array(json.dumps(e))}

    z = parts.get(f"dataset_{cohort}_{limit}_{cfg['cleanup']}", make, bind={"cleanup": body})
    return {"raw": {"gates": np.array([a.num_gates for a in refs], float),
                    "depth": np.array([a.depth() for a in refs], float), "secs": np.zeros(T)},
            "clean": {"gates": np.where(z["clean_ok"], z["clean_gates"], np.nan),
                      "depth": np.where(z["clean_ok"], z["clean_depth"], np.nan), "secs": z["clean_secs"]}}


def summarize(cfg, cohort, n, res, errs, data):
    T = len(next(iter(res.values()))["gates"])
    fs = FR.abc_frontier_stats(res)
    out = {"cohort": cohort, "n": n, "tables": T, "scripts": {}, "frontier": {}, "dataset": {}, "errors": errs}
    for s, v in res.items():
        ok = v["ok"]
        g = np.where(ok, v["gates"], np.nan)
        fewest = np.where(ok, v["gates"] == fs["min_gates"], np.nan)
        shallowest = np.where(ok, v["depth"] == fs["min_depth"], np.nan)
        out["scripts"][s] = {"tables": int(ok.sum()), "gates": mean_ci(g[ok]) if ok.any() else None,
                             "depth": float(v["depth"][ok].mean()) if ok.any() else None,
                             "secs": float(v["secs"][ok].mean()) if ok.any() else None,
                             "on_frontier": float(np.nanmean(np.where(ok, fs[f"on_frontier__{s}"], np.nan))),
                             "fewest_gates_share": float(np.nanmean(fewest)),
                             "least_depth_share": float(np.nanmean(shallowest))}
    out["frontier"] = {"min_gates": float(np.nanmean(fs["min_gates"])), "min_depth": float(np.nanmean(fs["min_depth"])),
                       "points": float(np.nanmean(fs["frontier_points"]))}
    for form, v in data.items():
        row = {"gates": float(np.nanmean(v["gates"])), "depth": float(np.nanmean(v["depth"])),
               "secs": float(np.nanmean(v["secs"])), "budgets": {}}
        for label, budget in [("all", None)] + [(f"{b}s", float(b)) for b in cfg.get("budgets", [])] + \
                             ([("matched", "matched")] if form == "clean" else []):
            sc = FR.score(v["gates"], v["depth"], v["secs"], res, budget)
            row["budgets"][label] = {k: (mean_ci(a[np.isfinite(a)]) if np.isfinite(a).any() else None)
                                     for k, a in sc.items()}
        row["minus_fewest_abc"] = mean_ci((v["gates"] - fs["min_gates"])[np.isfinite(v["gates"])])
        out["dataset"][form] = row
    return out


def report(r):
    f = lambda c, d=2: "—" if c is None else fmt_ci(c, d, False)  # noqa: E731
    g = lambda c, d=2: "—" if c is None else fmt_ci(c, d)  # noqa: E731
    L = [f"## {r['cohort']} ({r['n']} inputs, {r['tables']} tables)", "",
         f"ABC frontier per table: fewest gates {r['frontier']['min_gates']:.2f}, least depth "
         f"{r['frontier']['min_depth']:.2f}, {r['frontier']['points']:.2f} frontier points.", "",
         "| ABC script | tables | gates | depth | seconds per table | on frontier | fewest gates | least depth |",
         "|---|---|---|---|---|---|---|---|"]
    for s, v in r["scripts"].items():
        if v["gates"] is None:
            L.append(f"| {s} | 0 | — | — | — | — | — | — |")
            continue
        L.append(f"| {s} | {v['tables']} | {f(v['gates'])} | {v['depth']:.2f} | {v['secs']:.3f} | {v['on_frontier']:.3f} "
                 f"| {v['fewest_gates_share']:.3f} | {v['least_depth_share']:.3f} |")
    L += ["", "Dataset circuit placed on the frontier (size gap: its gates minus ABC's fewest at no greater depth; "
          "depth gap: its depth minus ABC's least at no more gates; hypervolume gain relative to ABC's own):", "",
          "| form | gates | depth | budget | dominated | size gap | depth gap | beyond on depth | hypervolume gain |",
          "|---|---|---|---|---|---|---|---|---|"]
    for form, v in r["dataset"].items():
        for b, s in v["budgets"].items():
            L.append(f"| {form} | {v['gates']:.2f} | {v['depth']:.2f} | {b} | {f(s['dominated'], 3)} | {g(s['size_gap'])} "
                     f"| {g(s['depth_gap'])} | {f(s['beyond_depth'], 3)} | {g(s['hv_gain'], 3)} |")
    L.append("")
    L.append(f"Dataset circuit minus ABC's fewest gates: as is {g(r['dataset']['raw']['minus_fewest_abc'])}, "
             f"after clean-up {g(r['dataset']['clean']['minus_fewest_abc'])}.")
    bad = {s: e for s, e in r["errors"].items() if e}
    if bad:
        L += ["", "Script failures (batches recorded as missing):"] + [f"- {s}: {e[:3]}" for s, e in bad.items()]
    return L + [""]


def main():
    cfg_path = os.path.abspath(sys.argv[1])
    with open(cfg_path) as fh:
        cfg = yaml.safe_load(fh)
    cfg["data_root"] = os.path.join(REPO, cfg.get("data_root", "datasets"))
    run_dir = os.path.join(REPO, "runs", cfg["id"])
    parts = Parts(run_dir)
    log = lambda m: print(f"{time.strftime('%H:%M:%S')} {m}", flush=True)  # noqa: E731
    t0 = time.time()
    res = {"id": cfg["id"], "commit": git_commit(), "abc": ABC.abc_bin(), "cohorts": {}, "missing": []}
    lines = [f"# {cfg['id']} results (auto-generated by scripts/abc_frontier.py)", "",
             f"Commit `{res['commit']}`. ABC scripts on fully specified PLAs; every circuit checked by exact "
             "simulation. Seconds are per table, from batches of "
             f"{cfg.get('chunk', 10)} tables in one ABC process, one batch per core.", ""]
    for cohort, limit in cfg["cohorts"].items():
        src = os.path.join(cfg["data_root"], C.COHORTS[cohort][0])
        if not os.path.exists(src):
            res["missing"].append(cohort)
            lines += [f"## {cohort}: data not found at `{src}`", ""]
            continue
        tabs, ints, abc, errs = abc_cohort(cfg, parts, cohort, limit, log)
        out = os.path.join(run_dir, f"frontier_{cohort}_{limit}.npz")
        np.savez_compressed(out + ".tmp.npz", **{f"{s}__{k}": v[k] for s, v in abc.items() for k in v})
        os.replace(out + ".tmp.npz", out)
        data = dataset_cohort(cfg, parts, tabs, ints, cohort, limit, log)
        r = summarize(cfg, cohort, tabs["n"], abc, errs, data)
        res["cohorts"][cohort] = r
        lines += report(r)
    write_results(cfg_path, res, lines)
    log(f"[done] {time.time() - t0:.0f} s; missing: {res['missing']}")


def load_frontier(run_dir: str, cohort: str, limit: int, scripts=None):
    """{script: {gates, depth, secs, ok}} written by this experiment, or None if it is not there."""
    path = os.path.join(run_dir, f"frontier_{cohort}_{limit}.npz")
    if not os.path.exists(path):
        return None
    with np.load(path) as z:
        keys = list(z.files)
        names = sorted({k.split("__")[0] for k in keys})
        return {s: {k: z[f"{s}__{k}"] for k in ("gates", "depth", "secs", "ok")}
                for s in names if scripts is None or s in scripts}


if __name__ == "__main__":
    guarded_main(main)
