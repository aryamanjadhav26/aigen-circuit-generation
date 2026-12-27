"""Provenance manifests for cached outputs (sample chunks, checkpoints, baseline caches).

A cache directory gets a small ``manifest.json`` that says what produced it. Before cached
outputs are reused, the manifest of the request is compared with the stored one:

* ``binding`` fields must match exactly (targets and their truth-table hash, checkpoint hash,
  K, temperature, grid, chunk size, the source code that produces the outputs, ...);
* ``provenance`` fields are recorded but not compared (git revision, time, host). The git
  revision changes whenever results are committed, so binding to it would throw away valid
  caches; the hash of the producing source files is bound instead.

A cache with outputs but no manifest is *legacy* (written before manifests existed): it is
reused with a warning so old experiments still render, and new outputs are never added to it
silently without saying so. See docs/evaluation.md, "Caches and provenance".
"""
from __future__ import annotations

import hashlib
import json
import os
import socket
import subprocess
import time
from typing import Dict, Iterable, Optional

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MANIFEST = "manifest.json"
VERSION = 1


class ManifestMismatch(RuntimeError):
    """Cached outputs were produced under different settings than requested."""


def array_digest(*arrays) -> str:
    """16 hex chars over the dtype, shape and bytes of each array (order matters)."""
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(np.asarray(a))
        h.update(f"{a.dtype.str}{a.shape}".encode())
        h.update(a.tobytes())
    return h.hexdigest()[:16]


def table_digest(tt_bits) -> str:
    """Digest of truth tables (T, m, R) as booleans, so the storage dtype does not matter."""
    return array_digest(np.asarray(tt_bits).astype(bool))


def file_digest(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def state_digest(state_dict) -> str:
    """Digest of a model's parameters and buffers (sorted by name), independent of the device."""
    import torch
    h = hashlib.sha256()
    for k in sorted(state_dict):
        v = state_dict[k]
        if isinstance(v, torch.Tensor):
            a = v.detach().cpu()
            if a.dtype in (torch.bfloat16, torch.float16):
                a = a.float()
            a = a.numpy()
        else:
            a = np.asarray(v)
        h.update(k.encode())
        h.update(f"{a.dtype.str}{a.shape}".encode())
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()[:16]


def config_digest(cfg) -> str:
    """Digest of a JSON-able config, independent of key order."""
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:16]


def code_digest(rel_paths: Iterable[str]) -> str:
    """Digest of source files (relative to the repository), line endings normalized."""
    h = hashlib.sha256()
    for rel in sorted(rel_paths):
        p = os.path.join(REPO, rel)
        h.update(rel.encode())
        if os.path.exists(p):
            with open(p, "rb") as f:
                h.update(f.read().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:16]


def git_revision() -> str:
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO,
                               capture_output=True, text=True).stdout.strip()
        return (sha or "unknown") + ("+dirty" if dirty else "")
    except OSError:
        return "unknown"


def provenance() -> dict:
    return {"git": git_revision(), "time": time.strftime("%Y-%m-%d %H:%M:%S"), "host": socket.gethostname()}


def read(directory: str) -> Optional[dict]:
    p = os.path.join(directory, MANIFEST)
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def write(directory: str, binding: dict, extra: Optional[dict] = None) -> dict:
    os.makedirs(directory, exist_ok=True)
    m = {"version": VERSION, "binding": binding, "provenance": {**provenance(), **(extra or {})}}
    p = os.path.join(directory, MANIFEST)
    with open(p + ".tmp", "w") as f:
        json.dump(m, f, indent=1, sort_keys=True, default=str)
    os.replace(p + ".tmp", p)
    return m


def differences(stored: dict, wanted: dict) -> Dict[str, tuple]:
    """Binding fields that differ: name -> (stored, wanted)."""
    norm = lambda d: json.loads(json.dumps(d, sort_keys=True, default=str))  # noqa: E731
    a, b = norm(stored), norm(wanted)
    return {k: (a.get(k), b.get(k)) for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)}


def bind(directory: str, binding: dict, has_outputs: bool, *, on_mismatch: str = "regenerate",
         stale_paths: Iterable[str] = (), log=print, what: str = "cache") -> str:
    """Bind a cache directory to ``binding`` before its outputs are reused or written.

    Returns ``"new"`` (nothing cached: manifest written), ``"match"`` (cached outputs are valid),
    or ``"legacy"`` (outputs without a manifest: reused with a warning, nothing written).
    On a mismatch: ``on_mismatch="refuse"`` raises ``ManifestMismatch``; ``"regenerate"`` moves
    ``stale_paths`` (and the old manifest) aside to ``<name>.stale-<time>``, writes the new
    manifest and returns ``"stale"`` so the caller regenerates. Nothing is deleted."""
    stored = read(directory)
    if stored is None:
        if has_outputs:
            log(f"[provenance] WARNING: {what} at {directory} has no manifest (written before manifests "
                "existed); reusing it as legacy outputs whose settings cannot be checked")
            return "legacy"
        write(directory, binding)
        return "new"
    diff = differences(stored.get("binding", {}), binding)
    if not diff:
        return "match"
    msg = (f"{what} at {directory} was produced under different settings: "
           + "; ".join(f"{k}: stored {a!r}, requested {b!r}" for k, (a, b) in diff.items()))
    if on_mismatch == "refuse":
        raise ManifestMismatch(msg)
    moved = [os.path.basename(m) for m in (move_aside(p, log=lambda *_: None)
                                           for p in list(stale_paths) + [os.path.join(directory, MANIFEST)]) if m]
    log(f"[provenance] {msg}. Moved the old outputs aside ({', '.join(moved)}) and regenerating.")
    write(directory, binding)
    return "stale"


def move_aside(path: str, log=print) -> Optional[str]:
    """Rename ``path`` to ``<path>.stale-<time>`` (used by --redo). Returns the new name."""
    if not os.path.exists(path):
        return None
    base = f"{path}.stale-{time.strftime('%Y%m%d-%H%M%S')}"
    dst, i = base, 1
    while os.path.exists(dst):                         # two moves in the same second
        dst, i = f"{base}-{i}", i + 1
    os.replace(path, dst)
    log(f"[provenance] moved {path} aside to {os.path.basename(dst)}")
    return dst
