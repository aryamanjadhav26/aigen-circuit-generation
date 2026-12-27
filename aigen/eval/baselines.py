"""Non-learned baselines on a cohort: ABC scripts (exact by construction) and the best
constant/literal. Results are cached per cohort under ``<data_root>/baselines`` because
cohorts are fixed and shared by every experiment.

Cache entries are keyed by ``<function id>#<truth-table digest>``, so an entry is only reused
for the same table contents (ids alone are positions in GraphBench, and Stage A's canonical
mode changes the table behind a row). Entries keyed by the bare id were written before this
(legacy): they are reused with a warning (never re-labelled as checked), and ``refresh=True``
recomputes them."""
from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List

import numpy as np

from .. import abc
from ..data.store import bits_to_int
from .manifest import table_digest

BASELINE_SCRIPTS = ["strash", "resyn2", "compress2rs", "size", "deepsyn", "delay"]


def _run(args):
    tables, n, script = args
    return [(a.size(), a.depth()) for a in abc.synthesize(tables, n, script)]


def cache_key(func_id, tt_row: np.ndarray, n: int) -> str:
    """Baseline cache key: function id plus the digest of its truth table (m, R) and n."""
    return f"{int(func_id)}#{table_digest(np.asarray(tt_row)[None])}n{int(n)}"


def abc_baselines(tt_bits: np.ndarray, n: int, cache_path: str, func_ids,
                  scripts: List[str] = BASELINE_SCRIPTS, workers: int = None, chunk: int = 25,
                  log=print, refresh: bool = False) -> Dict[str, Dict[str, list]]:
    """Size/depth of each ABC script on each table, aligned with ``func_ids``. The cache is
    keyed by function id and table digest, so subsets and supersets of a cohort reuse earlier
    work and a changed table never reuses another table's result. ``refresh`` recomputes the
    requested entries (``--redo baselines``)."""
    cache = {}
    if os.path.exists(cache_path):
        with open(cache_path) as f:
            cache = json.load(f)
    if len(func_ids) != len(tt_bits):
        raise ValueError(f"baselines: {len(func_ids)} ids for {len(tt_bits)} tables")
    keys = [cache_key(f, tt_bits[i], n) for i, f in enumerate(func_ids)]
    legacy_keys = [str(int(f)) for f in func_ids]
    cache["_format"] = {"key": "func_id#table_digest", "note": "bare-id keys are legacy (no content check)"}
    workers = workers or os.cpu_count()
    res = {}
    for s in scripts:
        have = cache.setdefault(s, {})
        if refresh:
            for k, lk in zip(keys, legacy_keys):
                have.pop(k, None)
                have.pop(lk, None)
        legacy = [i for i, k in enumerate(keys) if k not in have and legacy_keys[i] in have]
        if legacy:
            log(f"[baselines] WARNING: {s}: {len(legacy)} cached result(s) keyed by function id only (legacy, written "
                "before table digests); reused without a content check. Use --redo baselines to recompute.")
        miss = [i for i, k in enumerate(keys) if k not in have and legacy_keys[i] not in have]
        if miss:
            tables = [[bits_to_int(tt_bits[i, j]) for j in range(tt_bits.shape[1])] for i in miss]
            jobs = [(tables[i:i + chunk], n, s) for i in range(0, len(tables), chunk)]
            out = []
            with ProcessPoolExecutor(max_workers=workers) as ex:
                for r in ex.map(_run, jobs):
                    out.extend(r)
            for i, o in zip(miss, out):
                have[keys[i]] = list(o)
        if miss or refresh:
            _merge_write(cache_path, s, {keys[i]: have[keys[i]] for i in range(len(keys)) if keys[i] in have},
                         drop=legacy_keys if refresh else ())
        got = [have[k] if k in have else have[lk] for k, lk in zip(keys, legacy_keys)]
        res[s] = {"size": [v[0] for v in got], "depth": [v[1] for v in got]}
        log(f"[baselines] {s}: mean size {np.mean(res[s]['size']):.2f}, mean depth {np.mean(res[s]['depth']):.2f}")
    return res


def _merge_write(cache_path: str, script: str, entries: dict, drop=()) -> None:
    """Add ``entries`` under ``script`` to the cache file without losing another job's concurrent additions:
    under a lock directory, re-read the file, merge, and replace it through a unique temporary file."""
    import time as _time
    os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
    lock = cache_path + ".lock"
    for _ in range(600):
        try:
            os.mkdir(lock)
            break
        except FileExistsError:
            if _time.time() - os.path.getmtime(lock) > 600:      # a crashed writer's lock
                try:
                    os.rmdir(lock)
                except OSError:
                    pass
                continue
            _time.sleep(1)
    try:
        cur = {}
        if os.path.exists(cache_path):
            with open(cache_path) as f:
                cur = json.load(f)
        have = cur.setdefault(script, {})
        for k in drop:
            have.pop(k, None)
        have.update(entries)
        tmp = f"{cache_path}.{os.getpid()}.tmp"
        with open(tmp, "w") as f:
            json.dump(cur, f)
        os.replace(tmp, cache_path)
    finally:
        try:
            os.rmdir(lock)
        except OSError:
            pass


def baseline_summary(res: Dict[str, Dict[str, list]], ref_size: np.ndarray) -> Dict[str, dict]:
    """Every ABC result is exact, so exact rate = 1 and score = 100 * mean(ref / size)."""
    out = {}
    for s, v in res.items():
        size = np.maximum(np.asarray(v["size"], float), 1)
        out[s] = {"mean_size": float(size.mean()), "mean_depth": float(np.mean(v["depth"])),
                  "graphbench_score": float(100 * np.mean(ref_size / size)),
                  "size_ratio_vs_ref": float(np.mean(size / ref_size))}
    return out
