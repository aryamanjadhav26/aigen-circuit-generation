"""Start states and state files for the fixing program (docs/whole_aig_flow_handoff/fixing_program_2026-11-13.md).

* ``training_rows``: functions drawn from a dataset's *training* split (the four-input Stage A split ``npn_train`` or
  GraphBench ``in6_out1/train.npz``), never a table of a validation or test cohort.
* ``split_start``: a textbook split (``constructions.split_tree``: split on ``d`` inputs, the best constant or input at
  each leaf) placed in the every-cell grid by the reference placement (ASAP layers, random cell order and fan-in
  order), every other cell random legal wiring, exactly like the ``random`` start. Checked by simulation.
* State files (``save_states`` / ``load_states``): one ``.npz`` per (part, family) with the grid states ``x`` (N, V),
  their target tables ``tt`` (N, R) bool, the dataset ``row``, ``sample``, ``round`` (oracle-fixing rounds already
  applied; 0 for a start) and the grid.
"""
from __future__ import annotations

import json
import os
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from ..data.store import bits_to_int, load_refs
from ..eval import cohorts as C
from ..eval import manifest as M
from ..eval.constructions import split_tree
from ..layered import Grid, encode
from .grid import FULL, GridSpec, allowed_mask

SPLITS = {"split2": 2, "split3": 3, "split4": 4}
HELD_OUT = {4: ("C-A-test",), 6: ("C-B6-val", "C-B6-test")}


def legal_lists(grid: Grid) -> List[np.ndarray]:
    spec = GridSpec.build(grid, "cpu")
    on = torch.ones(1, grid.L, grid.W, dtype=torch.bool)
    return [np.flatnonzero(v) for v in allowed_mask(spec, on, FULL, False)[0].numpy()]


def train_source(n: int, data_root: str):
    """(refs path, row indices of the training split) for n inputs."""
    if n == 4:
        path = os.path.join(data_root, "stage_a", "refs_size.npz")
        rows = np.load(os.path.join(data_root, "stage_a", "splits.npz"))["npn_train"]
        return path, np.asarray(rows, np.int64)
    if n == 6:
        path = os.path.join(data_root, "graphbench", "in6_out1", "train.npz")
        d = np.load(path)
        return path, np.arange(len(d["func_id"]), dtype=np.int64)
    raise ValueError(f"no training split for {n} inputs")


def held_out_tables(n: int, data_root: str) -> set:
    """Every table (as an int) of the validation and test cohorts at n inputs."""
    out = set()
    for name in HELD_OUT[n]:
        c = C.resolve(name, data_root)
        d = load_refs(c["refs"])
        for r in c["rows"]:
            out.add(bits_to_int(d["tt_bits"][int(r)][0]))
    return out


def training_rows(n: int, count: int, seed: int, data_root: str, log=print) -> Dict[str, np.ndarray]:
    """``count`` training functions (uniform without replacement, then sorted): rows, tables (count, 1, R) bool and
    the refs path. Functions needing no gate and tables that also appear in a held-out cohort are excluded; the
    result is asserted to share no table with those cohorts."""
    path, rows = train_source(n, data_root)
    d = load_refs(path)
    rows = rows[d["num_gates"][rows] > 0]
    held = held_out_tables(n, data_root)
    tabs = np.array([bits_to_int(d["tt_bits"][int(r)][0]) for r in rows], dtype=object)
    clash = np.array([t in held for t in tabs], bool)
    if clash.any():
        log(f"[states] {int(clash.sum())} training rows share a table with a held-out cohort; excluded")
    rows = rows[~clash]
    if count > len(rows):
        raise ValueError(f"only {len(rows)} eligible training functions, {count} requested")
    pick = np.sort(np.random.default_rng(seed).choice(len(rows), size=count, replace=False))
    rows = rows[pick]
    tt = d["tt_bits"][rows]
    assert not any(bits_to_int(t[0]) in held for t in tt), "a training row overlaps a held-out cohort"
    return {"rows": rows, "tt": tt, "refs": path}


def split_seed(seed: int, kind: str, table: int, sample: int) -> int:
    """The random stream of one split start (E087's scheme, reused by E088 so its evaluation states are E087's)."""
    from ..eval.evaluate import _chunk_seed
    return _chunk_seed(seed, f"E087/start/{kind}", int(table) * 1000 + int(sample))


def split_start(grid: Grid, tt: int, depth: int, rng: np.random.Generator, legal) -> Optional[np.ndarray]:
    """The split on ``depth`` inputs placed in the grid, other cells random legal wiring; None if it does not fit.
    The returned state computes exactly the split's table (asserted by simulation)."""
    from .debug_loop import Circuit
    aig = split_tree(int(tt), grid.n, depth)
    x = encode(aig, grid, rng)
    if x is None:
        return None
    x = x.astype(np.int64)
    for v in np.flatnonzero(x == grid.null):
        x[v] = int(rng.choice(legal[v]))
    c = Circuit(grid, x, int(tt))
    if c.out != aig.simulate()[0]:
        raise AssertionError("placed split does not compute its own table")
    return x


def save_states(path: str, arrays: Dict[str, np.ndarray], binding: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path + ".tmp.npz", **arrays)
    os.replace(path + ".tmp.npz", path)
    with open(path + ".bind.json.tmp", "w") as f:
        json.dump(json.loads(json.dumps(binding, sort_keys=True, default=str)), f, indent=1, sort_keys=True)
    os.replace(path + ".bind.json.tmp", path + ".bind.json")


def states_current(path: str, binding: dict, log=print) -> bool:
    side = path + ".bind.json"
    if not os.path.exists(path):
        return False
    stored = json.load(open(side)) if os.path.exists(side) else None
    diff = M.differences(stored or {}, json.loads(json.dumps(binding, sort_keys=True, default=str)))
    if stored is None or diff:
        log(f"[states] {path}: " + ("no binding" if stored is None else "inputs changed (" + ", ".join(diff) + ")")
            + "; rebuilding")
        M.move_aside(path, log)
        M.move_aside(side, log)
        return False
    return True


def load_states(path: str) -> Dict[str, np.ndarray]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"state file {path} is missing; run scripts/capture_states.py first")
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def states_file(root: str, part: str, family: str) -> str:
    return os.path.join(root, f"{part}__{family}.npz")


def pack_states(xs: Sequence[np.ndarray], tts: Sequence[np.ndarray], rows, samples, rounds, grid: Grid,
                extra: Optional[Dict[str, np.ndarray]] = None) -> Dict[str, np.ndarray]:
    N = len(xs)
    out = {"x": np.stack(xs).astype(np.int16) if N else np.zeros((0, grid.num_vars), np.int16),
           "tt": np.stack(tts).astype(bool) if N else np.zeros((0, 1 << grid.n), bool),
           "row": np.asarray(rows, np.int64), "sample": np.asarray(samples, np.int64),
           "round": np.asarray(rounds, np.int64), "grid": np.array([grid.n, grid.L, grid.W])}
    out.update(extra or {})
    return out
