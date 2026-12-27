"""Fixed evaluation cohorts (docs/evaluation.md).

A cohort is a fixed, seeded subset of one split of one dataset. Its resolved row indices
and function ids are written once to ``experiments/cohorts/<name>.json`` and reused by
every experiment, so all reports are evaluated on identical tables. Functions that need
zero gates (constants and literals) are excluded: they are trivial and have no normalised
error.

On reuse the cohort is checked against the dataset's *contents*, not just its function ids
(GraphBench ids are positions, so they do not identify a table): a cohort file stores the digest
of its truth tables (``tt_sha256_16``) and resolution fails loudly if the tables now differ.
Cohort files written before that digest existed are checked by the reference file's digest
instead; if that differs, resolution fails unless ``AIGEN_ACCEPT_LEGACY_COHORT=1`` is set (the
contents then cannot be verified, and a warning says so).
"""
from __future__ import annotations

import hashlib
import json
import os
from typing import Dict, Tuple

import numpy as np

from ..data.store import load_refs
from .manifest import table_digest

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
COHORT_DIR = os.path.join(REPO, "experiments", "cohorts")

# name -> (reference file relative to the data root, split-index key or None, size)
COHORTS: Dict[str, Tuple[str, str, int]] = {
    "C-A-fit": ("stage_a/refs_size.npz", "npn_train", 500),
    "C-A-test": ("stage_a/refs_size.npz", "npn_test", 1000),
    "C-B6-fit": ("graphbench/in6_out1/train.npz", None, 500),
    "C-B6-val": ("graphbench/in6_out1/val.npz", None, 1000),
    "C-B6-test": ("graphbench/in6_out1/test.npz", None, 2000),
    # The same rows of C-B6-fit / C-B6-val with every table in its NPN canonical form, so runs pair up
    # table by table (scripts/prepare_npn_tables.py builds the data; the cohort files are copies).
    "C-B6N-fit": ("graphbench/in6_out1_npn/train.npz", None, 500),
    "C-B6N-val": ("graphbench/in6_out1_npn/val.npz", None, 1000),
    # 7- and 8-input validation tables, converted without the training split (not checked for overlap with
    # it; `python -m aigen.data.graphbench --configs in7_out1 in8_out1 --splits val --max-gates 100000
    # --out datasets/graphbench_big`). For no-training diagnostics only.
    "C-B7-val": ("graphbench_big/in7_out1/val.npz", None, 1000),
    "C-B8-val": ("graphbench_big/in8_out1/val.npz", None, 1000),
}
SEED = 0


def _file_digest(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


class CohortMismatch(RuntimeError):
    """A fixed cohort no longer matches the dataset it was drawn from."""


def cohort_table_digest(d, rows) -> str:
    """Digest of the cohort's truth tables, in cohort order."""
    return table_digest(d["tt_bits"][np.asarray(rows, dtype=np.int64)])


def check(c: dict, d, refs_path: str, log=print) -> str:
    """Verify a stored cohort against the loaded reference file. Returns how it was verified:
    ``"tables"`` (truth-table digest), ``"file"`` (legacy: reference file digest) or ``"unverified"``."""
    name = c.get("name", "?")
    rows = np.asarray(c["rows"], dtype=np.int64)
    if len(rows) and rows.max() >= len(d["func_id"]):
        raise CohortMismatch(f"cohort {name}: rows beyond the end of {refs_path}: dataset rebuilt differently?")
    if not np.array_equal(d["func_id"][rows], np.asarray(c["func_id"])):
        raise CohortMismatch(f"cohort {name} does not match {refs_path}: function ids differ (dataset rebuilt differently?)")
    if c.get("tt_sha256_16"):
        got = cohort_table_digest(d, rows)
        if got != c["tt_sha256_16"]:
            raise CohortMismatch(f"cohort {name}: the truth tables at its rows of {refs_path} changed "
                                 f"(digest {got}, cohort file says {c['tt_sha256_16']}). Same ids, different contents: "
                                 "the dataset was rebuilt differently. Refusing to evaluate.")
        return "tables"
    stored = c.get("refs_sha256_16")
    if stored:
        got = _file_digest(refs_path)
        if got == stored:
            return "file"
        msg = (f"cohort {name}: {refs_path} has digest {got}, the cohort file was made from {stored}. This legacy "
               "cohort file has no truth-table digest, so its contents cannot be verified.")
        if os.environ.get("AIGEN_ACCEPT_LEGACY_COHORT") == "1":
            log(f"[cohort] WARNING: {msg} Accepted because AIGEN_ACCEPT_LEGACY_COHORT=1.")
            return "unverified"
        raise CohortMismatch(msg + " Rebuild the data identically, or set AIGEN_ACCEPT_LEGACY_COHORT=1 to accept it.")
    log(f"[cohort] WARNING: cohort {name} records no dataset digest (legacy copy); only its function ids were checked.")
    return "unverified"


def resolve(name: str, data_root: str, log=print) -> dict:
    """Return {'name','refs','rows','func_id',...}; create the cohort file on first use. A stored
    cohort is checked against the dataset's contents (see ``check``)."""
    rel, split_key, size = COHORTS[name]
    refs_path = os.path.join(data_root, rel)
    path = os.path.join(COHORT_DIR, f"{name}.json")
    if os.path.exists(path):
        with open(path) as f:
            c = json.load(f)
        d = load_refs(refs_path)
        c["verified_by"] = check(c, d, refs_path, log=log)
        c["refs"] = refs_path
        return c
    d = load_refs(refs_path)
    rows = np.arange(len(d["func_id"]))
    if split_key is not None:
        sp = np.load(os.path.join(os.path.dirname(refs_path), "splits.npz"))
        rows = sp[split_key]
    rows = rows[d["num_gates"][rows] > 0]
    rng = np.random.default_rng(SEED)
    pick = np.sort(rng.choice(rows, size=min(size, len(rows)), replace=False))
    c = {"name": name, "refs_rel": rel, "split": split_key, "seed": SEED,
         "rows": pick.tolist(), "func_id": d["func_id"][pick].tolist(),
         "refs_sha256_16": _file_digest(refs_path), "tt_sha256_16": cohort_table_digest(d, pick)}
    os.makedirs(COHORT_DIR, exist_ok=True)
    with open(path + ".tmp", "w") as f:
        json.dump(c, f)
    os.replace(path + ".tmp", path)
    c["refs"] = refs_path
    c["verified_by"] = "tables"
    return c
