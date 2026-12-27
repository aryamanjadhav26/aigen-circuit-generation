"""Stage A: every 4-input single-output Boolean function (65,536), synthesised with ABC.

Outputs (in ``--out``, default ``datasets/stage_a``):

* ``refs_<script>.npz`` for each requested ABC script (see aigen.abc.SCRIPTS), rows
  aligned with ``func_id`` = the function's truth table as an integer.
* ``splits.npz`` with two schemes:
    - ``npn_{train,val,test}``: split by NPN class (held-out *classes*: hard OOD test).
    - ``rand_{train,val,test}``: split by function (classes shared; interpolation test).
  Constant and single-literal functions (zero ANDs) are kept in the data; whether they
  are used is decided by the training config.
* ``stats.json``.

Usage::

    python -m aigen.data.stage_a --out datasets/stage_a --scripts size delay --workers 8
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .. import abc
from ..truth import npn_canonical_all
from .store import save_refs

N = 4


def _synth_chunk(args):
    funcs, script = args
    return abc.synthesize([[int(f)] for f in funcs], N, script)


def build(out: str, scripts, workers: int, seed: int = 0, chunk: int = 512) -> dict:
    os.makedirs(out, exist_ok=True)
    funcs = np.arange(1 << (1 << N), dtype=np.int64)
    t0 = time.time()
    canon = npn_canonical_all(N)
    classes, cls_id = np.unique(canon, return_inverse=True)
    print(f"NPN classes: {len(classes)} ({time.time() - t0:.1f}s)")

    stats = {"n": N, "functions": int(len(funcs)), "npn_classes": int(len(classes)), "refs": {}}
    for script in scripts:
        t0 = time.time()
        jobs = [(funcs[i:i + chunk], script) for i in range(0, len(funcs), chunk)]
        aigs = []
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for res in ex.map(_synth_chunk, jobs):
                aigs.extend(res)
        save_refs(os.path.join(out, f"refs_{script}.npz"), N, [[int(f)] for f in funcs], aigs,
                  funcs, npn_class=cls_id.astype(np.int32))
        sizes = np.array([a.num_gates for a in aigs])
        depths = np.array([a.depth() for a in aigs])
        stats["refs"][script] = {"seconds": round(time.time() - t0, 1),
                                 "max_gates": int(sizes.max()), "mean_gates": float(sizes.mean()),
                                 "max_depth": int(depths.max()), "mean_depth": float(depths.mean())}
        print(script, stats["refs"][script])

    rng = np.random.default_rng(seed)
    perm_cls = rng.permutation(len(classes))
    n_val = n_test = round(0.1 * len(classes))
    test_c = set(perm_cls[:n_test].tolist())
    val_c = set(perm_cls[n_test:n_test + n_val].tolist())
    in_test = np.isin(cls_id, list(test_c))
    in_val = np.isin(cls_id, list(val_c))
    splits = {"npn_test": np.flatnonzero(in_test), "npn_val": np.flatnonzero(in_val),
              "npn_train": np.flatnonzero(~in_test & ~in_val)}
    p = rng.permutation(len(funcs))
    k = len(funcs) // 10
    splits.update(rand_test=np.sort(p[:k]), rand_val=np.sort(p[k:2 * k]), rand_train=np.sort(p[2 * k:]))
    np.savez_compressed(os.path.join(out, "splits.npz"), **splits)
    stats["splits"] = {k: int(len(v)) for k, v in splits.items()}
    stats["npn_split_classes"] = {"train": int(len(classes) - n_val - n_test), "val": n_val, "test": n_test}
    with open(os.path.join(out, "stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="datasets/stage_a")
    ap.add_argument("--scripts", nargs="+", default=["size", "delay"])
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    print(json.dumps(build(a.out, a.scripts, a.workers, a.seed), indent=2))


if __name__ == "__main__":
    main()
