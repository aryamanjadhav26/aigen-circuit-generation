"""Import the teammate's Stage A split so held-out NPN classes match exactly.

Their split files (docs/prior_work_handoff.md §1) are .npz files with a ``func`` column
holding the 4-input truth table as an integer. Our Stage A rows are indexed by that
integer (``func_id == row``), so a split is simply the list of functions.

    python -m aigen.data.import_split --train T.npz --val V.npz --test X.npz \\
        [--splits datasets/stage_a/splits.npz]

The output is merged into ``datasets/stage_a/splits.npz`` under the keys
``teammate_{train,val,test}`` (existing keys are kept).
"""
from __future__ import annotations

import argparse
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--splits", default="datasets/stage_a/splits.npz")
    ap.add_argument("--key", default="func")
    a = ap.parse_args()
    new = {}
    for name in ("train", "val", "test"):
        with np.load(getattr(a, name)) as z:
            f = np.unique(z[a.key].astype(np.int64))
        if f.min() < 0 or f.max() >= 1 << 16:
            raise ValueError(f"{name}: values are not 4-input truth tables")
        new[f"teammate_{name}"] = f
        print(f"{name}: {len(f)} functions")
    sets = [set(v.tolist()) for v in new.values()]
    if sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]:
        raise ValueError("teammate splits overlap")
    old = dict(np.load(a.splits)) if os.path.exists(a.splits) else {}
    old.update(new)
    np.savez_compressed(a.splits, **old)
    print(f"wrote keys {list(new)} into {a.splits}")


if __name__ == "__main__":
    main()
