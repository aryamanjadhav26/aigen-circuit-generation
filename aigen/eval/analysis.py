"""Helpers shared by the no-training experiment scripts: loading a saved generator, the cohort tables,
per-table scores, and resumable per-part results."""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import subprocess
import sys
from typing import Callable, Dict, Optional

import numpy as np
import torch

from ..aig import AIG
from ..data.store import load_refs
from ..model.state import best_literal_errors
from . import cohorts as C
from .evaluate import paired_bootstrap

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
EXIT_REQUEUE = 99


def git_commit() -> str:
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO,
                               capture_output=True, text=True).stdout.strip()
        return sha + ("+dirty" if dirty else "")
    except OSError:
        return "unknown"


def default_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def cohort_tables(name: str, data_root: str, limit: Optional[int] = None) -> dict:
    """The fixed tables of a cohort: tt (T, m, R), best_lit (T,), n, rows, and the row-aligned references."""
    c = C.resolve(name, data_root)
    d = load_refs(c["refs"])
    rows = np.asarray(c["rows"])
    if limit:
        rows = rows[:limit]
    tt = d["tt_bits"][rows]
    best = best_literal_errors(torch.from_numpy(tt).bool(), d["n"]).numpy().astype(float)
    return {"name": name, "tt": tt, "best_lit": best, "n": d["n"], "rows": rows, "refs": c["refs"], "data": d}


def per_table_scores(wrong: np.ndarray, best_lit: np.ndarray, R: int) -> Dict[str, np.ndarray]:
    """Per-table scores of (T, k) wrong rows: one sample and best of k, always kept apart."""
    ok = best_lit > 0
    den = np.where(ok, best_lit, 1.0)
    w = wrong.astype(float)
    best = w.min(1)
    return {"ne": np.where(ok, (w / den[:, None]).mean(1), np.nan), "bitacc": 1 - w.mean(1) / R,
            "exact": (w == 0).mean(1), "ne_best": np.where(ok, best / den, np.nan), "bitacc_best": 1 - best / R,
            "exact_any": (best == 0).astype(float)}


def mean_ci(a: np.ndarray) -> Dict[str, float]:
    """Mean over tables with a 95% bootstrap interval."""
    return paired_bootstrap(np.asarray(a, float), np.zeros(len(a)))


def fmt_ci(c: Dict[str, float], digits: int = 4, signed: bool = True) -> str:
    s = "+" if signed else ""
    return f"{c['diff']:{s}.{digits}f} [{c['lo']:{s}.{digits}f}, {c['hi']:{s}.{digits}f}]"


def samples_of_chunks(kind_dir: str, n: int, skip_greedy: bool = True):
    """Saved samples of a sampling run: (aigs [T][S], wrong (T, S)). The last column (greedy) is left out."""
    cdir = os.path.join(kind_dir, "chunks")
    files = sorted(f for f in os.listdir(cdir) if f.endswith(".npz") and not f.endswith(".tmp.npz"))
    aigs, wrong = [], []
    for f in files:
        z = np.load(os.path.join(cdir, f))
        nt, S = z["ngates"].shape
        keep = S - 1 if skip_greedy else S
        for t in range(nt):
            row = []
            for s in range(keep):
                ng = int(z["ngates"][t, s])
                row.append(AIG(n, [(int(x), int(y)) for x, y in z["gates"][t, s, :ng]], [int(z["outputs"][t, s, 0])]))
            aigs.append(row)
        wrong.append(z["wrong"][:, :keep])
    return aigs, np.concatenate(wrong)


def bits_of(t: int, R: int) -> np.ndarray:
    return np.array([(t >> r) & 1 for r in range(R)], dtype=bool)


_SPAWN_POOL: dict = {}


def _spawn_worker_init():
    torch.set_num_threads(1)                      # 16 workers x 16 intra-op threads would oversubscribe the CPUs


def _spawn_pool(workers: int):
    """One spawned pool per process, reused by every call: each worker imports torch and the caller's module
    once, not once per chunk. Closed at exit."""
    pool = _SPAWN_POOL.get(workers)
    if pool is None:
        import atexit
        pool = mp.get_context("spawn").Pool(workers, initializer=_spawn_worker_init)
        _SPAWN_POOL[workers] = pool
        atexit.register(pool.terminate)
    return pool


def parallel_map(fn, jobs, chunksize: int = 8, log=None, label: str = "") -> list:
    """Map over worker processes on Linux (the cluster), serially elsewhere. ``fn`` must be a top-level
    function.

    Workers are forked unless CUDA is already initialized in this process: forking after CUDA (and the
    thread pools it starts) can leave the children waiting forever on a lock copied in its held state, which
    hung E070's GPU jobs with every worker idle. Then a reused pool of spawned workers is used instead; their
    ``fn`` and jobs must be picklable, and they do not see globals the parent set at run time. ``log``, if
    given, receives a progress line about every tenth of the jobs."""
    workers = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
    if workers < 2 or "fork" not in mp.get_all_start_methods() or len(jobs) < 2 * chunksize:
        return [fn(j) for j in jobs]
    use_spawn = torch.cuda.is_available() and torch.cuda.is_initialized()
    if log is not None:
        log(f"{label}{len(jobs)} jobs on {workers} {'spawned' if use_spawn else 'forked'} workers")

    def run(pool):
        if log is None:
            return pool.map(fn, jobs, chunksize=chunksize)
        import time
        out, t0, step = [], time.time(), max(1, len(jobs) // 10)
        for i, r in enumerate(pool.imap(fn, jobs, chunksize=chunksize), 1):
            out.append(r)
            if i % step == 0 or i == len(jobs):
                log(f"{label}{i}/{len(jobs)} jobs ({time.time() - t0:.0f}s)")
        return out

    if use_spawn:
        return run(_spawn_pool(workers))
    with mp.get_context("fork").Pool(workers) as pool:
        return run(pool)


class Parts:
    """Finished parts of a long run, saved one by one, so a requeued job carries on where it stopped.

    ``get(key, make, bind=...)`` binds a part to what produced it (e.g. the checkpoint's digest, the settings and
    the code's digest): the binding is stored beside the part, and a part whose stored binding differs, or that
    has none, is moved aside (``.stale-<time>``) and recomputed. Parts fetched without ``bind`` are reused by
    name, as before."""

    def __init__(self, run_dir: str, log=print):
        self.dir = os.path.join(run_dir, "parts")
        self.log = log
        os.makedirs(self.dir, exist_ok=True)

    def get(self, key: str, make: Callable[[], dict], bind: Optional[dict] = None) -> dict:
        from . import manifest as M
        path = os.path.join(self.dir, key + ".npz")
        side = os.path.join(self.dir, key + ".bind.json")
        if os.path.exists(path) and bind is not None:
            stored = json.load(open(side)) if os.path.exists(side) else None
            diff = M.differences(stored or {}, bind)
            if stored is None or diff:
                self.log(f"[parts] {key}: " + ("no stored binding" if stored is None else
                                               "inputs changed (" + ", ".join(diff) + ")") + "; recomputing")
                M.move_aside(path, self.log)
                M.move_aside(side, self.log)
        if os.path.exists(path):
            with np.load(path, allow_pickle=False) as z:
                return {k: z[k] for k in z.files}
        out = {k: np.asarray(v) for k, v in make().items()}
        np.savez_compressed(path + ".tmp.npz", **out)
        os.replace(path + ".tmp.npz", path)
        if bind is not None:
            with open(side + ".tmp", "w") as f:
                json.dump(json.loads(json.dumps(bind, sort_keys=True, default=str)), f, indent=1, sort_keys=True)
            os.replace(side + ".tmp", side)
        return out


def part_binding(ckpt: Optional[str], settings: dict, code: tuple, **extra) -> dict:
    """The usual binding of a diagnostic part: the checkpoint's contents, the settings, and the code's digest."""
    from . import manifest as M
    return {"ckpt_sha": M.file_digest(ckpt) if ckpt and os.path.exists(ckpt) else None,
            "settings": json.loads(json.dumps(settings, sort_keys=True, default=str)),
            "code_sha": M.code_digest(code), **extra}


def write_results(cfg_path: str, res: dict, lines: list) -> str:
    out = os.path.join(os.path.dirname(os.path.abspath(cfg_path)), "results")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "results.json"), "w") as f:
        json.dump(res, f, indent=1, default=float)
    with open(os.path.join(out, "results.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return out


def guarded_main(main: Callable[[], None]) -> None:
    """Exit with the requeue code when a stop signal interrupted the work."""
    from ..model.train import Interrupted, install_signal_handlers
    install_signal_handlers()
    try:
        main()
    except Interrupted as e:
        print(f"[run] interrupted: {e}; exit {EXIT_REQUEUE} for requeue", flush=True)
        sys.exit(EXIT_REQUEUE)
