#!/usr/bin/env python
"""Run a whole experiment from its config, interrupt-safely.

    python scripts/run_experiment.py experiments/E001_ebase/config.yaml
    python scripts/run_experiment.py <config> --only report          # re-render the report
    python scripts/run_experiment.py <config> --redo eval_b6_C-B6-val  # force one stage (its cached outputs
                                                                       # are moved aside, not reused)

Every stage writes its outputs atomically and leaves a marker in ``runs/<id>/done/``;
re-running skips finished stages, resumes training from ``last.pt`` and evaluation from
the last finished chunk. On SIGTERM/SIGUSR1/SIGINT the current stage checkpoints and the
process exits with code 99 (the Slurm wrapper requeues on 99).

Stages, in order:
  unit_tests   G0: pytest (core, data, model)
  data         check datasets, resolve the fixed evaluation cohorts
  baselines    ABC baselines + best literal on every evaluation cohort (cached per cohort)
  overfit      G1: overfit `overfit.count` training functions (no augmentation)
  train_<arm>  train each arm (fixed number of steps)
  eval_<arm>_<cohort>      model samples (K + greedy) on each cohort
  random_<arm>_<cohort>    random-source control (uniform legal policy, same limits)
  shuffled_<arm>_<cohort>  shuffled-T control (conditioned on an unrelated table)
  report       metrics, paired bootstrap comparisons, gates -> experiments/<dir>/results/
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import traceback

import numpy as np
import torch
import yaml

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO)

from aigen.data.store import load_refs  # noqa: E402
from aigen.eval import cohorts as C  # noqa: E402
from aigen.truth import npn_canonical_all  # noqa: E402
from aigen.eval.baselines import abc_baselines, baseline_summary  # noqa: E402
from aigen.eval import manifest as M  # noqa: E402
from aigen.eval.evaluate import (cosolved_size, load_records, paired_bootstrap, sample_cohort,  # noqa: E402
                                 shuffle_adjusted, shuffled_targets, stored_K, summarize, table_metrics)
from aigen.model.sampler import model_policy, random_policy  # noqa: E402
from aigen.model.train import Interrupted, build_from_ckpt, install_signal_handlers, stop_requested, train  # noqa: E402
from aigen.model.train_data import load_refset  # noqa: E402
from aigen.eval.probe import last_gate_probe  # noqa: E402
from aigen.graph import evaluate as graph_eval, train as graph_train  # noqa: E402


def is_graph(cfg_or_meta: dict) -> bool:
    return cfg_or_meta.get("family") == "graph"

EXIT_REQUEUE = 99

# Report rows whose names are kept for old reports but do not say what they measure.
LEGACY_LABELS = {"s_raw16": "s_raw16 (legacy name: best of K, not of 16)",
                 "legacy_bitacc_best10": "legacy_bitacc_best10 (best of min(10, K))"}
COMPUTE_KEYS = ["compute_wall_s", "compute_net_calls", "compute_sim_states", "compute_gain_candidates"]


# The single change of an experiment that a recipe-based gate inherits (E079: placement_loss; E080: schedule).
CHANGE_KEYS = ("placement_loss", "schedule")
RECIPES = {"E039": "experiments/E039_self_conditioning/seed0/config.yaml"}


def recipe_defaults(name: str) -> dict:
    """``train_defaults`` of a named recipe (or of the config file at that path), verbatim."""
    path = os.path.join(REPO, RECIPES.get(name, name))
    with open(path) as f:
        return dict(yaml.safe_load(f)["train_defaults"])


def gate_train_cfg(cfg: dict):
    """(training config, the change) of the 6-input memorization gate: the named recipe's ``train_defaults``,
    this experiment's ``CHANGE_KEYS`` from its ``train_defaults`` and then from the gate block, the gate's grid and
    training block, the experiment's seed."""
    o = cfg["gate_6input"]
    td = cfg.get("train_defaults", {})
    change = {k: td[k] for k in CHANGE_KEYS if k in td}
    change.update({k: o[k] for k in CHANGE_KEYS if k in o})
    tcfg = {**recipe_defaults(o.get("recipe", "E039")), **change, "grid": dict(o["grid"]), **o["train"],
            "seed": cfg.get("seed", 0)}
    if (td.get("net") or {}).get("liveness_input"):
        tcfg["net"] = {**tcfg.get("net", {}), "liveness_input": True}
        change["liveness_input"] = True
    return tcfg, change


def overfit_split(cfg: dict):
    """The training split the overfit check (G1) draws from: ``overfit.split`` if given, else the split
    of an arm trained on the same reference file (Stage A: ``npn_train``), else None (the whole file
    is training data, as for GraphBench's train.npz)."""
    o = cfg["overfit"]
    if "split" in o:
        return o["split"]
    for a in cfg.get("arms", {}).values():
        if a.get("refs") == o["refs"] and a.get("split"):
            return a["split"]
    return None


def overfit_rows(num_gates: np.ndarray, split_rows, count: int, seed: int) -> np.ndarray:
    """G1's functions: ``count`` nontrivial rows drawn only from the declared training split."""
    cand = np.flatnonzero(num_gates > 0)
    if split_rows is not None:
        cand = np.intersect1d(cand, np.asarray(split_rows))
    if len(cand) < count:
        raise ValueError(f"overfit: only {len(cand)} nontrivial training rows for {count} functions")
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(cand, size=count, replace=False))


def stage_outputs(stage: str, run_dir: str, cfg: dict):
    """Cached outputs a stage owns in this experiment's run directory (what ``--redo`` invalidates).
    Outputs of other experiments (``from_ckpt`` arms, ``compare_to`` runs) are never listed."""
    if stage == "overfit":
        return [os.path.join(run_dir, "overfit")]
    if stage == "gate6":
        return [os.path.join(run_dir, "gate6")]
    if stage.startswith("train_"):
        arm = stage[len("train_"):]
        if arm in cfg["arms"] and not cfg["arms"][arm].get("from_ckpt"):
            return [os.path.join(run_dir, "arms", arm, "ckpt")]
        return []
    for kind in ("eval", "random", "shuffled", "fbshuffled"):
        if stage.startswith(kind + "_"):
            rest = stage[len(kind) + 1:]
            for arm in sorted(cfg["arms"], key=len, reverse=True):
                if rest.startswith(arm + "_"):
                    return [os.path.join(run_dir, "arms", arm, "eval", rest[len(arm) + 1:], kind)]
    return []


def git_commit() -> str:
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO,
                               capture_output=True, text=True).stdout.strip()
        return sha + ("+dirty" if dirty else "")
    except OSError:
        return "unknown"


class Runner:
    def __init__(self, cfg_path: str, device: str = None):
        self.cfg_path = os.path.abspath(cfg_path)
        with open(cfg_path) as f:
            self.cfg = yaml.safe_load(f)
        self.exp_dir = os.path.dirname(self.cfg_path)
        self.id = self.cfg["id"]
        self.data_root = os.path.join(REPO, self.cfg.get("data_root", "datasets"))
        self.run_dir = os.path.join(REPO, "runs", self.id)
        self.done_dir = os.path.join(self.run_dir, "done")
        os.makedirs(self.done_dir, exist_ok=True)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.logf = open(os.path.join(self.run_dir, "run.log"), "a")
        self.ev = self.cfg.get("eval", {})

    # ------------------------------------------------------------- utilities
    def log(self, msg):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
        print(line, flush=True)
        self.logf.write(line + "\n")
        self.logf.flush()

    def is_done(self, stage):
        return os.path.exists(os.path.join(self.done_dir, stage))

    def mark(self, stage, info=None):
        with open(os.path.join(self.done_dir, stage), "w") as f:
            json.dump({"time": time.time(), **(info or {})}, f)

    def stages(self):
        s = ["unit_tests", "data", "baselines"]
        if self.cfg.get("overfit"):
            s.append("overfit")
        if self.cfg.get("gate_6input"):
            s.append("gate6")
        for arm, a in self.cfg["arms"].items():
            s.append(f"train_{arm}")
            for c in a["eval_cohorts"]:
                s.append(f"eval_{arm}_{c}")
                for ctl in self.arm_controls(arm):
                    s.append(f"{ctl}_{arm}_{c}")
                if self.cfg.get("probe", True):
                    s.append(f"probe_{arm}_{c}")
        s.append("report")
        return s

    def arm_controls(self, arm):
        return self.cfg["arms"][arm].get("controls", self.cfg.get("controls", ["random", "shuffled"]))

    def arm_ev(self, arm):
        """Sampling settings of one arm: the experiment's, with the arm's ``eval`` on top."""
        return {**self.ev, **self.cfg["arms"][arm].get("eval", {})}

    def canonical_rows(self, rows, d):
        """Stage A rows -> the row of each function's NPN representative. Wrong rows and exactness
        carry over between a function and its representative, since an NPN transform is a bijection."""
        if not np.array_equal(d["func_id"][rows], rows):
            raise ValueError("canonical: expects a reference file with one row per function")
        out = npn_canonical_all(d["n"])[rows]
        if not np.array_equal(d["npn_class"][out], d["npn_class"][rows]):
            raise ValueError("canonical: representative left its NPN class")
        return out

    def cohort(self, name):
        c = C.resolve(name, self.data_root)
        d = load_refs(c["refs"])
        rows = np.asarray(c["rows"])
        if self.ev.get("max_tables"):                       # smoke tests only
            rows = rows[: self.ev["max_tables"]]
            c = {**c, "rows": rows.tolist()}
        if self.cfg.get("canonical"):                       # every table is replaced by its representative
            rows = self.canonical_rows(rows, d)
            # the ids must name the tables actually evaluated (baseline caches are keyed by them)
            c = {**c, "rows": rows.tolist(), "func_id": d["func_id"][rows].tolist()}
        return c, d["tt_bits"][rows], d["num_gates"][rows].astype(float), d["depth"][rows], d["n"]

    def arm_meta(self, arm):
        ck = torch.load(self.ckpt_path(arm), map_location="cpu", weights_only=False)
        return ck, ck["meta"]

    def ckpt_path(self, arm):
        src = self.cfg["arms"][arm].get("from_ckpt")       # sampling-only arm: reuse a finished model
        if src:
            return os.path.join(REPO, src)
        return os.path.join(self.run_dir, "arms", arm, "ckpt", "final.pt")

    def metrics(self, d, tt, n, ref_size, ref_depth, L_cap, K=None, strict=True):
        """Per-table metrics of one sampling run, with stop-on-match metrics where traced. K is always
        the run's own stored K (its sampled columns; the greedy column is kept out). ``K``, if given, is
        what the caller expected: a different stored K is logged, never used to slice the run."""
        rec = load_records(d)
        if len(rec["exact"]) != len(tt):
            raise ValueError(f"{d}: {len(rec['exact'])} tables stored, {len(tt)} in the cohort; rows do not align")
        man = M.read(d)                                # legacy sample sets have no manifest: row count only
        if man is not None and "targets_sha" in man.get("binding", {}):
            if man["binding"]["targets_sha"] != M.table_digest(np.asarray(tt)):
                msg = f"{d}: its samples were drawn for other targets than this cohort's"
                if strict:
                    raise M.ManifestMismatch(msg)
                self.log(f"[report] WARNING: {msg} (a parent in another table frame)")
        Ks = stored_K(rec)
        if K is not None and K != Ks:
            self.log(f"[report] note: {d} holds K={Ks} samples per table (expected K={K}); "
                     f"its metrics use its own K={Ks}")
        tm = table_metrics(rec, tt, n, ref_size, ref_depth, L_cap)
        tr = graph_eval.load_trace(d)
        if tr is not None:
            tm.update(graph_eval.trace_metrics(tr, Ks))
        return tm

    def arm_refset(self, arm):
        a = self.cfg["arms"][arm]
        rs = load_refset(os.path.join(self.data_root, a["refs"]))
        if a.get("split"):
            sp = np.load(os.path.join(os.path.dirname(os.path.join(self.data_root, a["refs"])), "splits.npz"))
            rows = sp[a["split"]]
            if self.cfg.get("canonical"):                   # one training table per NPN class
                rows = np.unique(self.canonical_rows(rows, load_refs(os.path.join(self.data_root, a["refs"]))))
            rs = rs.subset(rows)
        return rs

    # ----------------------------------------------------------------- stages
    def run_stage(self, stage):
        if stage == "unit_tests":
            r = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests"], cwd=REPO,
                               capture_output=True, text=True)
            tail = (r.stdout + r.stderr)[-3000:]
            with open(os.path.join(self.run_dir, "unit_tests.log"), "w") as f:
                f.write(r.stdout + r.stderr)
            self.log(f"[G0] pytest rc={r.returncode}\n{tail[-600:]}")
            if r.returncode != 0:
                raise SystemExit("G0 unit tests failed; see runs/<id>/unit_tests.log")
            return {"rc": 0, "summary": tail.strip().splitlines()[-1]}
        if stage == "data":
            info = {}
            names = sorted({c for a in self.cfg["arms"].values() for c in a["eval_cohorts"]})
            for nm in names:
                c, tt, *_ = self.cohort(nm)
                info[nm] = {"tables": len(c["rows"]), "refs": c["refs_rel"]}
                self.log(f"[data] cohort {nm}: {len(c['rows'])} tables from {c['refs_rel']}")
            return info
        if stage == "baselines":
            out = {}
            names = sorted({c for a in self.cfg["arms"].values() for c in a["eval_cohorts"]})
            for nm in names:
                c, tt, ref_size, _, n = self.cohort(nm)
                scripts = self.cfg.get("baseline_scripts")
                kw = {"scripts": scripts} if scripts else {}
                res = abc_baselines(tt, n, os.path.join(self.data_root, "baselines", f"{nm}.json"),
                                    c["func_id"][:len(tt)], log=self.log,
                                    workers=int(os.environ["SLURM_CPUS_PER_TASK"]) if os.environ.get("SLURM_CPUS_PER_TASK") else None,
                                    refresh="baselines" in getattr(self, "refresh", ()), **kw)
                out[nm] = baseline_summary(res, ref_size)
            return out
        if stage == "overfit":
            return self.overfit()
        if stage == "gate6":
            return self.gate6()
        if stage.startswith("train_"):
            arm = stage[len("train_"):]
            a = self.cfg["arms"][arm]
            if a.get("from_ckpt"):                         # sampling-only arm: another run's finished model
                path = self.ckpt_path(arm)
                if not os.path.exists(path):
                    raise FileNotFoundError(f"train_{arm}: from_ckpt {a['from_ckpt']} does not exist")
                self.log(f"[train_{arm}] uses the finished checkpoint {a['from_ckpt']} (sha {M.file_digest(path)})")
                return {"ckpt": a["from_ckpt"], "from_ckpt": True, "ckpt_sha": M.file_digest(path)}
            rs = self.arm_refset(arm)
            # an arm may name its own training seed (E076: two seeds in one experiment); sampling keeps the
            # experiment's seed, so every arm is evaluated with the same random numbers
            tcfg = {**self.cfg.get("train_defaults", {}), **a["train"], "seed": a.get("seed", self.cfg.get("seed", 0))}
            if "schedule" in a:                              # E080: an arm's noise schedule (training and sampling)
                tcfg["schedule"] = a["schedule"]
            self.log(f"[train_{arm}] {len(rs)} references, cfg={tcfg}")
            fn = graph_train.train if is_graph(tcfg) else train
            path = fn(tcfg, rs, os.path.dirname(self.ckpt_path(arm)), self.device, log=self.log)
            return {"ckpt": os.path.relpath(path, REPO)}
        if stage.startswith("probe_"):
            arm, cname = self._split_arm_cohort(stage[len("probe_"):])
            return self.probe(arm, cname)
        for ctl in ("eval", "random", "shuffled", "fbshuffled"):
            if stage.startswith(ctl + "_"):
                arm, cname = self._split_arm_cohort(stage[len(ctl) + 1:])
                return self.sample(ctl, arm, cname)
        if stage == "report":
            return self.report()
        raise ValueError(stage)

    def _split_arm_cohort(self, rest):
        for arm in sorted(self.cfg["arms"], key=len, reverse=True):     # longest name first: b6_x before b6
            if rest.startswith(arm + "_"):
                return arm, rest[len(arm) + 1:]
        raise ValueError(rest)

    def cohort_refset(self, c, T):
        return load_refset(c["refs"]).subset(np.asarray(c["rows"])[:T])

    def sample_graph(self, kind, arm, cname, ck, meta):
        c, tt, ref_size, ref_depth, n = self.cohort(cname)
        out_dir = os.path.join(self.run_dir, "arms", arm, "eval", cname, kind)
        net, cond = None, None
        if kind != "random":
            net = graph_train.build_from_ckpt(ck, self.device)
            if kind == "shuffled":
                sh = shuffled_targets(tt, n, seed=self.cfg.get("seed", 0))
                cond = sh["cond"]
                with open(os.path.join(self.run_dir, f"shuffle_{cname}.json"), "w") as f:
                    json.dump({"pi": sh["pi"].tolist()}, f)
        rs = self.cohort_refset(c, len(tt)) if meta["grid_mode"] == "shape" else None
        ev = self.arm_ev(arm)
        if ev.get("sampler"):                               # sampling-only override (E058): which reverse step
            meta = {**meta, "noise": {**(meta.get("noise") or {}), "sampler": ev["sampler"]}}
        rec = graph_eval.sample_cohort_graph(net, meta, tt, rs, out_dir, f"{kind}_{arm}_{cname}",
                                             K=ev.get("K", 16), temperature=ev.get("temperature", 1.0),
                                             tables_per_chunk=ev.get("tables_per_chunk", 32),
                                             seed=self.cfg.get("seed", 0), device=self.device,
                                             cond_tt_bits=cond, log=self.log, roll_feedback=kind == "fbshuffled",
                                             seed_tag=f"eval_{arm}_{cname}" if kind == "fbshuffled" else None,
                                             native_error_trace=kind == "eval" and (ev.get("native_error_trace", False) or (
                                                 bool(ck.get("cfg", {}).get("transition")) and cname == "C-B6-val")),
                                             shape_variant=self.cfg["arms"][arm].get("shape_variant"))
        s = summarize(self.metrics(out_dir, tt, n, ref_size, ref_depth, meta["L_cap"], K=ev.get("K", 16)))
        self.log(f"[{kind}_{arm}_{cname}] exact@1={s['exact_rate']:.4f} pass@16={s.get('pass@16', float('nan')):.4f} "
                 f"NE={s['ne']:.3f} bitacc={s['legacy_bitacc_single']:.4f} "
                 f"stop-on-match={s.get('sop_exact_rate', float('nan')):.4f}")
        return s

    def sample(self, kind, arm, cname):
        ck, meta = self.arm_meta(arm)
        if is_graph(meta):
            return self.sample_graph(kind, arm, cname, ck, meta)
        mode = ck["cfg"]["mode"]
        c, tt, ref_size, ref_depth, n = self.cohort(cname)
        out_dir = os.path.join(self.run_dir, "arms", arm, "eval", cname, kind)
        cond = None
        if kind == "random":
            pol = random_policy(meta["w_max"])
        else:
            pol = model_policy(build_from_ckpt(ck, self.device))
            if kind == "shuffled":
                sh = shuffled_targets(tt, n, seed=self.cfg.get("seed", 0))
                cond = sh["cond"]
                with open(os.path.join(self.run_dir, f"shuffle_{cname}.json"), "w") as f:
                    json.dump({"pi": sh["pi"].tolist()}, f)
        pid = "uniform legal policy" if kind == "random" else f"checkpoint {M.file_digest(self.ckpt_path(arm))}"
        rec = sample_cohort(pol, tt, n, out_dir, f"{kind}_{arm}_{cname}", mode=mode, L_cap=meta["L_cap"],
                            w_max=meta["w_max"], g_cap=meta["g_cap"], K=self.ev.get("K", 16),
                            temperature=self.ev.get("temperature", 1.0),
                            tables_per_chunk=self.ev.get("tables_per_chunk", 32),
                            seed=self.cfg.get("seed", 0), device=self.device, cond_tt_bits=cond, log=self.log,
                            policy_id=pid)
        s = summarize(table_metrics(rec, tt, n, ref_size, ref_depth, meta["L_cap"]))
        self.log(f"[{kind}_{arm}_{cname}] exact@1={s['exact_rate']:.4f} pass@16={s.get('pass@16', float('nan')):.4f} "
                 f"NE={s['ne']:.3f}")
        return s

    def probe(self, arm, cname):
        ck, meta = self.arm_meta(arm)
        if is_graph(meta):
            return {"skipped": "the last-gate probe is defined for the bottom-up generator only"}
        c, *_ = self.cohort(cname)
        rs = load_refset(c["refs"]).subset(np.asarray(c["rows"]))
        res = last_gate_probe(model_policy(build_from_ckpt(ck, self.device)), rs, ck["cfg"]["mode"], self.device)
        self.log(f"[probe_{arm}_{cname}] last-gate completion: top1={res['top1']:.3f} top5={res['top5']:.3f} "
                 f"ref_hit={res['ref_hit']:.3f} chance={res['chance']:.4f} ({res['tables']} tables)")
        return res

    def overfit(self):
        o = self.cfg["overfit"]
        refs_path = os.path.join(self.data_root, o["refs"])
        split = overfit_split(self.cfg)                    # only the declared training split (Stage A: npn_train)
        tcfg = {**self.cfg.get("train_defaults", {}), **o["train"], "seed": self.cfg.get("seed", 0)}
        return self.memorization_gate(o, tcfg, refs_path, split, "overfit", "G1")

    def gate6(self):
        """The 6-input memorization gate of E079 / E080: memorize ``count`` GraphBench training functions on a
        named recipe's training block (E039) plus this experiment's one change (``CHANGE_KEYS`` from
        ``train_defaults``, then the gate's own keys), on the gate's grid."""
        o = self.cfg["gate_6input"]
        tcfg, change = gate_train_cfg(self.cfg)
        self.log(f"[gate6] recipe {o.get('recipe', 'E039')} plus {change or 'nothing'}")
        return self.memorization_gate(o, tcfg, os.path.join(self.data_root, o["refs"]), None, "gate6", "gate6")

    def memorization_gate(self, o, tcfg, refs_path, split, out_name, tag):
        rs_all = load_refset(refs_path)
        split_rows = np.load(os.path.join(os.path.dirname(refs_path), "splits.npz"))[split] if split else None
        rows = overfit_rows(rs_all.num_gates, split_rows, o.get("count", 32), self.cfg.get("seed", 0))
        self.log(f"[{tag}] {len(rows)} functions from {'split ' + split if split else 'the whole training file'}")
        rs = rs_all.subset(rows)
        out = os.path.join(self.run_dir, out_name)
        K = o.get("K", 16)
        tt = rs.tt
        state = {"best": 0.0}

        def eval_fn(net, meta, step):
            ev_dir = os.path.join(out, f"eval_step{step}")
            if is_graph(meta):
                rec = graph_eval.sample_cohort_graph(net, meta, tt.astype(np.uint8), rs, ev_dir, f"{out_name}@{step}",
                                                     K=K, seed=self.cfg.get("seed", 0), device=self.device,
                                                     log=lambda *_: None)
            else:
                rec = sample_cohort(model_policy(net), tt, rs.n, ev_dir, f"overfit@{step}", mode=tcfg["mode"],
                                    L_cap=meta["L_cap"], w_max=meta["w_max"], g_cap=meta["g_cap"], K=K,
                                    seed=self.cfg.get("seed", 0), device=self.device, log=lambda *_: None)
            ex = float(rec["exact"][:, :K].mean())
            state["best"] = max(state["best"], ex)
            self.log(f"[{tag}] step {step}: exact@1 on the {len(rows)} memorization functions = {ex:.3f}")
            return {"exact@1": ex, "stop": ex >= o.get("pass_exact", 0.95)}

        fn = graph_train.train if is_graph(tcfg) else train
        path = fn(tcfg, rs, out, self.device, eval_fn=eval_fn, log=self.log)
        ck = torch.load(path, map_location="cpu", weights_only=False)
        evals = [h["eval"] for h in ck["history"] if "eval" in h]
        best = max([e["exact@1"] for e in evals], default=0.0)
        passed = best >= o.get("pass_exact", 0.95)
        self.log(f"[{tag}] {'PASS' if passed else 'FAIL'}: best exact@1 {best:.3f}")
        if not passed and self.cfg.get("abort_on_gate_fail", False):
            raise SystemExit(f"{tag} failed")
        return {"best_exact@1": best, "pass": passed, "rows": rows.tolist(), "split": split, "evals": evals,
                "steps": int(ck["step"])}

    # ----------------------------------------------------------------- report
    def misaligned(self, d, tt, remapped=False):
        """Why another run's samples at ``d`` cannot be paired row by row with this cohort, or None.
        Checks the stored row count, and the target digest where the run has a manifest (unless the
        comparison maps the cohort to another one by design, e.g. NPN-canonical tables)."""
        try:
            got = len(load_records(d)["exact"])
        except (OSError, ValueError, KeyError) as e:
            return f"unreadable samples ({e})"
        if got != len(tt):
            return f"{got} tables stored, {len(tt)} in this cohort"
        man = M.read(d)
        if man and not remapped and man["binding"].get("targets_sha") not in (None, M.table_digest(tt)):
            return "its target tables differ from this cohort's (manifest digest)"
        return None

    def report(self):
        res = {"id": self.id, "commit": git_commit(), "config": self.cfg, "stages": {}, "arms": {}, "gates": {}}
        for st in self.stages():
            p = os.path.join(self.done_dir, st)
            if os.path.exists(p) and st != "report":
                with open(p) as f:
                    res["stages"][st] = json.load(f)
        lines = [f"# {self.id} results (auto-generated by scripts/run_experiment.py)", "",
                 f"Commit `{res['commit']}`. Metric definitions: docs/evaluation.md. "
                 "`eval` = model, `random` = random-source control, `shuffled` = shuffled-T control.", ""]
        if self.cfg.get("note"):
            lines += [f"**{self.cfg['note']}**", ""]
        if "overfit" in res["stages"]:
            g1 = res["stages"]["overfit"]
            res["gates"]["G1"] = {"pass": g1["pass"], "best_exact@1": g1["best_exact@1"]}
            lines += [f"**G1 (overfit {len(g1['rows'])} functions):** {'PASS' if g1['pass'] else 'FAIL'} "
                      f"— best exact@1 = {g1['best_exact@1']:.3f}", ""]
        if "gate6" in res["stages"]:
            g6 = res["stages"]["gate6"]
            res["gates"]["gate6"] = {"pass": g6["pass"], "best_exact@1": g6["best_exact@1"]}
            lines += [f"**6-input memorization gate ({len(g6['rows'])} functions, recipe "
                      f"{self.cfg['gate_6input'].get('recipe', 'E039')} plus this experiment's change):** "
                      f"{'PASS' if g6['pass'] else 'FAIL'} — best exact@1 = {g6['best_exact@1']:.3f} "
                      f"(by update {g6.get('steps', '?')})", ""]
        keys = ["exact_rate", "pass@1", "pass@4", "pass@8", "pass@16", "greedy_exact", "ne", "s_raw1", "s_raw16",
                "size_ratio", "smaller_than_ref", "best_exact_depth", "ref_depth", "mean_depth", "depth_compliance",
                "truncated",
                "legacy_bitacc_single", "legacy_bitacc_best10", "legacy_exact_single"]
        # rows added after these reports began: shown only when some column has them
        new_keys = ["K", "best_of_K_exact", "best_of_K_bitacc", "best_of_K_score"] + COMPUTE_KEYS
        for arm, a in self.cfg["arms"].items():
            if not os.path.exists(self.ckpt_path(arm)):
                continue
            ck, meta = self.arm_meta(arm)
            res["arms"][arm] = {"meta": meta, "steps": ck["step"], "cohorts": {}}
            if ck["cfg"].get("transition"):
                res["arms"][arm]["training"] = {"binding": ck["binding"], "compute": ck.get("compute", {}),
                    "transition_state": ck["transition_state"], "history": ck.get("history", [])}
            mode = ck["cfg"].get("mode") or f"graph/{meta.get('grid_mode')}"
            lines += [f"## Arm `{arm}` (mode={mode}, steps={ck['step']}, limits={meta})", ""]
            for cname in a["eval_cohorts"]:
                c, tt, ref_size, ref_depth, n = self.cohort(cname)
                tms, row, Ks, shuf_other, notes = {}, {}, {}, {}, []
                K = self.arm_ev(arm).get("K", 16)
                for kind in ["eval"] + self.arm_controls(arm):
                    d = os.path.join(self.run_dir, "arms", arm, "eval", cname, kind)
                    if os.path.isdir(os.path.join(d, "chunks")) and self.is_done(f"{kind}_{arm}_{cname}"):
                        tms[kind] = self.metrics(d, tt, n, ref_size, ref_depth, meta["L_cap"], K=K)
                        row[kind] = summarize(tms[kind])
                        Ks[kind] = int(row[kind]["K"])
                for ext_name, ext in (self.cfg.get("compare_to") or {}).items():
                    # ``cohort_map``: the other run scored the same tables under another cohort name
                    other = (ext.get("cohort_map") or {}).get(cname, cname)
                    d = os.path.join(REPO, ext["run_dir"], "arms", ext["arm"], "eval", other, "eval")
                    if ext.get("cohort", cname) == cname and os.path.isdir(os.path.join(d, "chunks")):
                        e_ckpt = ext.get("ckpt") or os.path.join(ext["run_dir"], "arms", ext["arm"], "ckpt", "final.pt")
                        e_meta = torch.load(os.path.join(REPO, e_ckpt), map_location="cpu", weights_only=False)["meta"]
                        why = self.misaligned(d, tt, remapped=other != cname)
                        if why:
                            notes.append(f"{ext_name} not compared: {why}")
                            continue
                        # each source is scored with its own stored K (never this arm's K)
                        tms[ext_name] = self.metrics(d, tt, n, ref_size, ref_depth, e_meta["L_cap"], strict=not ext.get("cohort_map"))
                        row[ext_name] = summarize(tms[ext_name])
                        Ks[ext_name] = int(row[ext_name]["K"])
                        ds = os.path.join(os.path.dirname(d), "shuffled")
                        if os.path.isdir(os.path.join(ds, "chunks")) and not self.misaligned(ds, tt, remapped=other != cname):
                            shuf_other[ext_name] = self.metrics(ds, tt, n, ref_size, ref_depth, e_meta["L_cap"], strict=not ext.get("cohort_map"))
                comps = {}
                cmp_keys = [k for k in ("exact_rate", "ne", "pass@8", "pass@16", "sop_exact_rate")
                            if k in tms.get("eval", {})]
                if "eval" in tms:
                    for other in tms:
                        if other == "eval":
                            continue
                        comps[f"model_minus_{other}"] = {
                            m_: paired_bootstrap(tms["eval"][m_], tms[other][m_]) for m_ in cmp_keys if m_ in tms[other]}
                        if other in ("random", "shuffled"):
                            continue
                        # parent comparisons: budgets, the paired co-solved size guardrail and, where both
                        # shuffled-target controls exist, the shuffled-adjusted error difference
                        cv = comps[f"model_minus_{other}"]
                        cv["budget"] = {"K": Ks["eval"], "K_other": Ks[other], "matched": Ks["eval"] == Ks[other]}
                        cv["size_cosolved"] = cosolved_size(tms["eval"], tms[other], Ks["eval"], Ks[other])
                        if "shuffled" in tms and other in shuf_other:
                            cv["ne_shuffle_adjusted"] = shuffle_adjusted(tms["eval"]["ne"], tms[other]["ne"],
                                                                         tms["shuffled"]["ne"], shuf_other[other]["ne"])
                        if Ks["eval"] != Ks[other]:
                            notes.append(f"budgets differ: this arm K={Ks['eval']}, {other} K={Ks[other]}. Per-sample rates "
                                         "and pass@k (k up to the smaller K) are compared; best-of-K metrics and co-solved "
                                         "sizes are not")
                bl = {}
                if self.is_done("baselines"):
                    kw = {"scripts": self.cfg["baseline_scripts"]} if self.cfg.get("baseline_scripts") else {}
                    bl = baseline_summary(abc_baselines(tt, n, os.path.join(self.data_root, "baselines", f"{cname}.json"),
                                                        c["func_id"][:len(tt)], log=lambda *_: None, **kw), ref_size)
                res["arms"][arm]["cohorts"][cname] = {"summary": row, "comparisons": comps, "abc": bl, "notes": notes}
                lines += [f"### {cname} ({len(c['rows'])} tables)", "",
                          "| metric | " + " | ".join(row) + " |", "|---|" + "---|" * len(row)]
                traced = [k for k in row.get("eval", {}) if k.startswith(
                    ("sop_", "raw_solved", "ever_match", "lost_correct", "guess_wrong"))]
                shown = keys + [k for k in new_keys if any(k in v for v in row.values())] + traced
                for k in shown:
                    lines.append(f"| {LEGACY_LABELS.get(k, k)} | " + " | ".join(f"{row[r].get(k, float('nan')):.4f}" for r in row) + " |")
                lines += ["", "| paired comparison (model − X) | " + " | ".join(f"Δ{k} [95% CI]" for k in cmp_keys) + " |",
                          "|---|" + "---|" * len(cmp_keys)]
                for cn, cv in comps.items():
                    lines.append(f"| {cn} | " + " | ".join(
                        f"{cv[m_]['diff']:+.4f} [{cv[m_]['lo']:+.4f}, {cv[m_]['hi']:+.4f}]" if m_ in cv else "n/a"
                        for m_ in cmp_keys) + " |")
                for cn, cv in comps.items():
                    if "size_cosolved" in cv:
                        sc = cv["size_cosolved"]
                        size_txt = (f"{sc['relative_change']:+.2%} on {sc['n_cosolved']} co-solved tables" if sc["status"] == "ok"
                                    else sc["status"])
                        adj = cv.get("ne_shuffle_adjusted")
                        adj_txt = (f"; normalized error minus the shuffled-control shift {adj['diff']:+.4f} "
                                   f"[{adj['lo']:+.4f}, {adj['hi']:+.4f}]" if adj else "")
                        lines += ["", f"{cn}: K {cv['budget']['K']} vs {cv['budget']['K_other']}; smallest exact size / "
                                  f"reference, paired: {size_txt}{adj_txt}."]
                if notes:
                    lines += [""] + [f"Note: {x}." for x in notes]
                if bl:
                    lines += ["", "| ABC baseline | mean size | mean depth | GraphBench score | size / ref |", "|---|---|---|---|---|"]
                    for s, v in bl.items():
                        lines.append(f"| {s} | {v['mean_size']:.2f} | {v['mean_depth']:.2f} | {v['graphbench_score']:.2f} | {v['size_ratio_vs_ref']:.3f} |")
                probes = {}
                pm = os.path.join(self.done_dir, f"probe_{arm}_{cname}")
                if os.path.exists(pm):
                    probes["model"] = json.load(open(pm))
                for ext_name, ext in (self.cfg.get("compare_to") or {}).items():
                    pe = os.path.join(REPO, ext["run_dir"], "done", f"probe_{ext['arm']}_{cname}")
                    if os.path.exists(pe):
                        probes[ext_name] = json.load(open(pe))
                if probes:
                    res["arms"][arm]["cohorts"][cname]["probe"] = probes
                    lines += ["", "| last-gate probe | top1 | top5 | ref_hit | chance (uniform) | tables |", "|---|---|---|---|---|---|"]
                    for pn, pv in probes.items():
                        lines.append(f"| {pn} | {pv['top1']:.4f} | {pv['top5']:.4f} | {pv['ref_hit']:.4f} | {pv['chance']:.4f} | {pv['tables']} |")
                lines.append("")
                # G2: NE < 1 and below random and shuffled (CI excludes 0)
                g2 = None
                if all(k in comps for k in ("model_minus_random", "model_minus_shuffled")) and "eval" in row:
                    g2 = bool(row["eval"]["ne"] < 1 and comps["model_minus_random"]["ne"]["hi"] < 0
                              and comps["model_minus_shuffled"]["ne"]["hi"] < 0)
                    res["gates"][f"G2_{arm}_{cname}"] = g2
                    lines += [f"**G2 on {cname}:** {'PASS' if g2 else 'FAIL'} (NE<1 and NE below random and shuffled-T, CI excludes 0)", ""]
        # pre-registered arm-vs-arm comparisons on the same cohort (e.g. phi vs phi-control)
        for a1, a2, cname in self.cfg.get("compare_arms", []):
            d1 = os.path.join(self.run_dir, "arms", a1, "eval", cname, "eval")
            d2 = os.path.join(self.run_dir, "arms", a2, "eval", cname, "eval")
            if not (self.is_done(f"eval_{a1}_{cname}") and self.is_done(f"eval_{a2}_{cname}")):
                continue
            c, tt, ref_size, ref_depth, n = self.cohort(cname)
            L1 = self.arm_meta(a1)[1]["L_cap"]
            L2 = self.arm_meta(a2)[1]["L_cap"]
            t1 = self.metrics(d1, tt, n, ref_size, ref_depth, L1)
            t2 = self.metrics(d2, tt, n, ref_size, ref_depth, L2)
            keys2 = [k for k in ("exact_rate", "ne", "pass@4", "pass@8", "pass@16", "sop_exact_rate") if k in t1 and k in t2]
            cmp = {k: paired_bootstrap(t1[k], t2[k]) for k in keys2}
            res.setdefault("arm_comparisons", {})[f"{a1}_minus_{a2}_{cname}"] = cmp
            lines += [f"## Arm comparison `{a1}` − `{a2}` on {cname}", "",
                      "| " + " | ".join(f"Δ{k} [95% CI]" for k in keys2) + " |", "|" + "---|" * len(keys2),
                      "| " + " | ".join(f"{cmp[k]['diff']:+.4f} [{cmp[k]['lo']:+.4f}, {cmp[k]['hi']:+.4f}]" for k in keys2) + " |", ""]
        out_dir = os.path.join(self.exp_dir, "results")
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "results.json"), "w") as f:
            json.dump(res, f, indent=1, default=float)
        with open(os.path.join(out_dir, "results.md"), "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        self.log(f"[report] wrote {os.path.relpath(out_dir, REPO)}/results.{{json,md}}")
        return {"gates": res["gates"]}

    # ------------------------------------------------------------------- main
    def invalidate(self, stage):
        """``--redo``: remove the stage's marker *and* its cached outputs, so it really runs again.
        Outputs are moved aside (``<dir>.stale-<time>``), never deleted; baseline caches (shared by
        every experiment) are recomputed for this experiment's tables instead."""
        p = os.path.join(self.done_dir, stage)
        if os.path.exists(p):
            os.remove(p)
        for path in stage_outputs(stage, self.run_dir, self.cfg):
            M.move_aside(path, log=self.log)
        if stage == "baselines":
            self.refresh.add("baselines")
        if stage.startswith("train_"):                     # samples of the old model are stale too
            arm = stage[len("train_"):]
            for st in self.stages():
                kind = next((k for k in ("eval", "random", "shuffled", "fbshuffled", "probe") if st.startswith(k + "_")), None)
                if kind is None or self._split_arm_cohort(st[len(kind) + 1:])[0] != arm:
                    continue
                if self.is_done(st) or any(os.path.exists(x) for x in stage_outputs(st, self.run_dir, self.cfg)):
                    self.log(f"[redo] {stage} also invalidates {st}")
                    self.invalidate(st)

    def run(self, only=None, redo=()):
        install_signal_handlers()
        stages = self.stages()
        self.refresh = set()
        for st in redo:
            self.invalidate(st)
        todo = [s for s in stages if (only is None or s in only)]
        self.log(f"[run] {self.id} on {self.device} ({torch.cuda.get_device_name(0) if self.device.type == 'cuda' else 'cpu'}), "
                 f"commit {git_commit()}; stages: {todo}")
        for st in todo:
            # A completion marker alone is trusted only for cheap setup stages. Training and sampling stages
            # always run: they reuse their outputs after checking those outputs' bindings (config and data for a
            # checkpoint, targets / checkpoint / settings for samples), and refuse or regenerate stale ones.
            if self.is_done(st) and st in ("unit_tests", "data") and not (only and st in only):
                continue
            if stop_requested():
                raise Interrupted("stop requested between stages")
            t0 = time.time()
            self.log(f"[stage] {st} ...")
            info = self.run_stage(st) or {}
            info["seconds"] = round(time.time() - t0, 1)
            self.mark(st, info)
            self.log(f"[stage] {st} done in {info['seconds']} s")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--only", nargs="+", help="run only these stages (also re-runs them)")
    ap.add_argument("--redo", nargs="+", default=[],
                    help="re-run these stages: remove their markers and move their cached outputs aside")
    ap.add_argument("--device", default=None)
    ap.add_argument("--list", action="store_true", help="print the stage list and exit")
    a = ap.parse_args()
    r = Runner(a.config, a.device)
    if a.list:
        for s in r.stages():
            print(("✓ " if r.is_done(s) else "· ") + s)
        return
    try:
        r.run(only=a.only, redo=a.redo)
    except Interrupted as e:
        r.log(f"[run] interrupted: {e}; exit {EXIT_REQUEUE} for requeue")
        sys.exit(EXIT_REQUEUE)
    except SystemExit:
        raise
    except Exception:
        r.log("[run] FAILED\n" + traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
