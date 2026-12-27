"""GraphBench ``chipdesign`` (Stoll et al., GraphBench, ICML 2026) -> AIGen reference files.

Two equivalent input routes, both using the official fixed 80/10/10 split:

1. ``--source raw`` (default): download the official archive (the same URL the
   ``graphbench-lib`` loader uses), unzip, and read ``Data/{train,val,test}.pth``
   directly. Needs only torch + numpy; no torch_geometric.
2. ``--source loader``: go through ``graphbench.Loader(root, "chipdesign")``
   (requires ``pip install graphbench-lib torch_geometric``).

Every graph is converted to an AIG in our canonical AIGER numbering and *verified by
exact simulation* against its stored truth vectors. The node-type column mapping, the
PI order, and the row bit-order of ``truth_vectors`` are detected from data (the prior
project recorded an MSB-first row convention for GraphBench; we check rather than
assume) and written to ``conventions.json``. Graphs that fail verification are dropped
and counted.

Output layout::

    <out>/in{n}_out{m}/{train,val,test}.npz      reference files (aigen.data.store format)
    <out>/in{n}_out{m}/stats.json
    <out>/conventions.json

Usage::

    python -m aigen.data.graphbench --root datasets/graphbench_raw --out datasets/graphbench \\
        --configs in6_out1 --max-gates 64
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np

from ..aig import AIG
from .store import bits_to_int, save_refs

GRAPHBENCH_URL = ("https://huggingface.co/datasets/log-rwth-aachen/Graphbench_chipdesign/"
                  "resolve/main/chipdesign.zip")
SPLITS = ("train", "val", "test")


# ----------------------------------------------------------------------- download
def download(root: str, url: str = GRAPHBENCH_URL) -> Path:
    """Download + unzip the official archive into ``root``; return the ``Data`` dir."""
    root_p = Path(root)
    found = _find_data_dir(root_p)
    if found is not None:
        print(f"[graphbench] using existing raw data in {found}")
        return found
    root_p.mkdir(parents=True, exist_ok=True)
    zpath = root_p / "chipdesign.zip"
    if not zpath.exists():
        print(f"[graphbench] downloading {url} -> {zpath}")
        tmp = zpath.with_suffix(".part")
        with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
            total = int(r.headers.get("Content-Length", 0))
            done = 0
            while True:
                chunk = r.read(1 << 22)
                if not chunk:
                    break
                f.write(chunk)
                done += len(chunk)
                if total:
                    print(f"\r  {done / 2**20:.0f}/{total / 2**20:.0f} MiB", end="", file=sys.stderr)
        print(file=sys.stderr)
        tmp.rename(zpath)
    print(f"[graphbench] unzipping {zpath}")
    with zipfile.ZipFile(zpath) as z:
        z.extractall(root_p)
    found = _find_data_dir(root_p)
    if found is None:
        raise FileNotFoundError(f"no Data/{{train,val,test}}.pth found under {root_p}")
    return found


def _find_data_dir(root: Path) -> Optional[Path]:
    if not root.exists():
        return None
    for p in root.rglob("train.pth"):
        if (p.parent / "val.pth").exists() and (p.parent / "test.pth").exists():
            return p.parent
    return None


# ------------------------------------------------------------------- raw samples
_CONFIG_RE = re.compile(r"^(?:in(\d+)_out(\d+)|(\d+)in_(\d+)out)$")


def canonical_config(key: str) -> Optional[Tuple[str, int, int]]:
    """Config key -> (``in{n}_out{m}``, n, m), or None for non-config keys.

    The released ``.pth`` files spell keys ``6in_1out``; our directories, cohorts and
    CLI use ``in6_out1``. Both spellings are accepted everywhere.
    """
    mt = _CONFIG_RE.match(key)
    if mt is None:
        return None
    n, m = (int(g) for g in mt.groups() if g is not None)
    return f"in{n}_out{m}", n, m


def _canonical_configs(configs: Optional[List[str]]) -> Optional[set]:
    if not configs:
        return None
    out = set()
    for c in configs:
        cc = canonical_config(c)
        if cc is None:
            raise ValueError(f"bad config name {c!r}; expected in{{n}}_out{{m}} or {{n}}in_{{m}}out")
        out.add(cc[0])
    return out


Sample = Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int]  # x, ei, ea, tv, n, m


# A top-level config key as pickled: BINUNICODE ('X', 4-byte length) + "6in_1out" etc.
_TOPKEY_RE = re.compile(rb"X(.{4})(\d+in_\d+out|in\d+_out\d+)", re.S)


def _load_config_slices(pth: Path, wanted: Optional[set]) -> Optional[dict]:
    """Unpickle only the wanted configs' values from an official ``.pth``; None if unsure.

    The released files are torch zip archives holding a single uncompressed
    ``data.pkl`` with no tensor storages: a protocol-2 pickle of ``{config: {field:
    nested lists}}``. Loading all of ``train.pth`` (4.3 GB) needs more RAM than a
    laptop has, while ``6in_1out`` is the first ~335 MB. Each top-level value is a
    contiguous opcode range between two key headers, so it can be unpickled alone
    unless it refers back to memo entries set by an earlier config (later configs
    reuse the field-name strings). Any such failure returns None and the caller
    falls back to a full ``torch.load``.
    """
    import mmap
    import pickle
    try:
        with zipfile.ZipFile(pth) as z:
            infos = [i for i in z.infolist() if i.filename.endswith("data.pkl")]
            if len(infos) != 1 or infos[0].compress_type != zipfile.ZIP_STORED or \
                    any(i.filename.split("/")[-2] == "data" for i in z.infolist()):
                return None
            info = infos[0]
        with open(pth, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            h = info.header_offset
            start = h + 30 + int.from_bytes(mm[h + 26:h + 28], "little") \
                + int.from_bytes(mm[h + 28:h + 30], "little")
            end = start + info.file_size
            if mm[start:start + 3] != b"\x80\x02}" or mm[end - 2:end] != b"u.":
                return None
            heads = []                                  # (header start, value start, key)
            for mt in _TOPKEY_RE.finditer(mm, start, end - 2):
                key = mt.group(2).decode()
                if int.from_bytes(mt.group(1), "little") != len(key) or canonical_config(key) is None:
                    continue
                p = mt.end()
                p += 2 if mm[p:p + 1] == b"q" else 5 if mm[p:p + 1] == b"r" else 0  # BINPUT
                heads.append((mt.start(), p, key))
                seen = {canonical_config(k)[0] for _, _, k in heads}
                if wanted and wanted <= seen and canonical_config(key)[0] not in wanted:
                    break                               # every wanted value is now bounded
            if wanted and not wanted <= {canonical_config(k)[0] for _, _, k in heads}:
                return None
            out = {}
            for j, (_, vs, key) in enumerate(heads):
                if wanted and canonical_config(key)[0] not in wanted:
                    continue
                ve = heads[j + 1][0] if j + 1 < len(heads) else end - 2
                out[key] = pickle.loads(b"\x80\x02" + mm[vs:ve] + b".")
            return out
    except (pickle.UnpicklingError, KeyError, ValueError, EOFError, IndexError, OSError) as e:
        print(f"[graphbench] slice load of {pth.name} failed ({e!r}); using full torch.load")
        return None


def iter_raw(data_dir: Path, split: str, configs: Optional[List[str]]) -> Iterator[Tuple[str, int, Sample]]:
    wanted = _canonical_configs(configs)
    pth = data_dir / f"{split}.pth"
    raw = _load_config_slices(pth, wanted)
    if raw is None:
        import torch
        raw = torch.load(pth, weights_only=False)
    for raw_key, cd in raw.items():
        cc = canonical_config(raw_key)
        if cc is None or (wanted and cc[0] not in wanted):
            continue
        key, n, m = cc
        for i in range(len(cd["x"])):
            yield key, i, (np.asarray(cd["x"][i]), np.asarray(cd["edge_index"][i]),
                           np.asarray(cd["edge_attr"][i]), np.asarray(cd["truth_vectors"][i]), n, m)


def iter_loader(root: str, split: str, configs: Optional[List[str]]) -> Iterator[Tuple[str, int, Sample]]:
    from graphbench import Loader  # type: ignore
    ds = Loader(root, "chipdesign").load()
    ds = ds[split] if isinstance(ds, dict) else ds  # loader API returns per-split datasets
    wanted = _canonical_configs(configs)
    for i, d in enumerate(ds):
        cc = canonical_config(getattr(d, "config_key", f"in{int(d.num_inputs)}_out{int(d.num_outputs)}"))
        key = cc[0] if cc else None
        if wanted and key not in wanted:
            continue
        yield key, i, (d.x.numpy(), d.edge_index.numpy(), d.edge_attr.numpy(),
                       np.asarray(d.truth_vectors), int(d.num_inputs), int(d.num_outputs))


# ------------------------------------------------------------------- conversion
def truth_from_vector(tv: np.ndarray, n: int, msb: bool) -> int:
    """GraphBench vector (length 2**n, -1 padded) -> our int truth table.

    ``msb=True``: entry k corresponds to the input vector whose PI 0 is the most
    significant bit of k; ``msb=False``: PI 0 is the least significant bit.
    """
    R = 1 << n
    v = np.asarray(tv[:R]).astype(np.int64)
    if v.shape[0] != R or (v < 0).any():
        raise ValueError("truth vector has wrong length or padding")
    if msb:
        rows = np.arange(R)
        rev = np.zeros(R, dtype=np.int64)
        for i in range(n):
            rev |= ((rows >> i) & 1) << (n - 1 - i)
        v = v[rev]  # our row r reads GraphBench entry with reversed bit order
    return bits_to_int(v)


def graph_to_aig(x: np.ndarray, ei: np.ndarray, ea: np.ndarray, n: int, m: int,
                 reverse_pis: bool = False, flip_edges: bool = False) -> Tuple[AIG, int]:
    """Convert one GraphBench graph to an AIG. Returns (aig, number_of_AND_nodes).

    Node types are inferred from in-degree (0 = input/constant, 1 = output, 2 = AND);
    the one-hot ``x`` is not needed. Inputs and outputs keep their order of appearance
    (optionally reversed for inputs); ``flip_edges`` handles target->source storage.
    """
    N = x.shape[0]
    ei = ei if ei.shape[0] == 2 else ei.T
    if flip_edges:
        ei = ei[::-1]
    inv = np.asarray(ea).reshape(-1).astype(np.int64)
    fanin: List[List[Tuple[int, int]]] = [[] for _ in range(N)]
    fanout_cnt = np.zeros(N, dtype=np.int64)
    for (s, t), neg in zip(ei.T.tolist(), inv.tolist()):
        fanin[t].append((s, int(neg)))
        fanout_cnt[s] += 1
    indeg = np.array([len(f) for f in fanin])
    if (indeg > 2).any():
        raise ValueError("node with in-degree > 2")
    sources = [v for v in range(N) if indeg[v] == 0]
    outs = [v for v in range(N) if indeg[v] == 1 and fanout_cnt[v] == 0]
    ands = [v for v in range(N) if indeg[v] == 2]
    # A source with no fan-out and not needed can be an unused PI; a constant would be
    # a source beyond the n PIs.
    pis = sources[:n] if not reverse_pis else list(reversed(sources[:n]))
    consts = sources[n:]
    if len(sources) < n or len(outs) != m or len(ands) + len(sources) + len(outs) != N:
        raise ValueError(f"unexpected structure: {len(sources)} sources, {len(outs)} outputs, "
                         f"{len(ands)} ANDs for n={n}, m={m}")
    aig = AIG(n)
    lit: Dict[int, int] = {v: 2 * (i + 1) for i, v in enumerate(pis)}
    for c in consts:
        lit[c] = 0
    # topological order of ANDs (Kahn)
    remaining = {v: 2 for v in ands}
    children: Dict[int, List[int]] = {}
    for v in ands:
        for s, _ in fanin[v]:
            children.setdefault(s, []).append(v)
    for v in ands:
        remaining[v] = sum(1 for s, _ in fanin[v] if s not in lit)
    ready = [v for v in ands if remaining[v] == 0]
    while ready:
        v = ready.pop()
        (s0, n0), (s1, n1) = fanin[v]
        lit[v] = aig.add_and(lit[s0] ^ n0, lit[s1] ^ n1)
        for c in children.get(v, []):
            remaining[c] -= 1
            if remaining[c] == 0:
                ready.append(c)
    if len(aig.gates) != len(ands):
        raise ValueError("graph has a cycle")
    for o in outs:
        s, neg = fanin[o][0]
        aig.outputs.append(lit[s] ^ neg)
    return aig, len(ands)


CONVENTIONS = [(msb, rev, flip) for msb in (True, False) for rev in (False, True)
               for flip in (False, True)]


def detect_convention(samples: List[Sample]) -> Tuple[bool, bool, bool]:
    score = Counter()
    for (x, ei, ea, tv, n, m) in samples:
        for msb, rev, flip in CONVENTIONS:
            try:
                aig, _ = graph_to_aig(x, ei, ea, n, m, reverse_pis=rev, flip_edges=flip)
                tts = [truth_from_vector(tv[j], n, msb) for j in range(m)]
            except ValueError:
                continue
            if aig.simulate() == tts:
                score[(msb, rev, flip)] += 1
    if not score:
        raise RuntimeError("no (row order, PI order) convention reproduces the truth vectors")
    # (msb, reverse PIs) and (lsb, keep PIs) are the same mapping and always tie; prefer
    # keeping the stored PI order, then stored edge direction, for determinism.
    top = max(score.values())
    best = min((c for c, v in score.items() if v == top), key=lambda c: (c[1], c[2], not c[0]))
    cnt = top
    print(f"[graphbench] convention scores (msb, reverse_pis, flip_edges) -> matches: {dict(score)}")
    if cnt < 0.99 * len(samples):
        raise RuntimeError(f"best convention only matches {cnt}/{len(samples)} probe graphs")
    return best


# ------------------------------------------------------------------------- main
def convert(samples_by_split, out: str, configs: List[str], max_gates: int, probe: int = 200,
            splits=SPLITS) -> dict:
    """Convert the given splits. Without ``train`` among them, val/test tables are not checked against the
    training split (fine for no-training diagnostics; ``stats.json`` records it)."""
    os.makedirs(out, exist_ok=True)
    configs = sorted(_canonical_configs(configs) or [])
    report: dict = {"configs": {}}
    conv = None
    for cfg in configs:
        stats: dict = {"dropped": Counter(), "kept": {}, "splits": list(splits),
                       "checked_against_train": "train" in splits}
        train_tts = set()
        cdir = Path(out) / cfg
        cdir.mkdir(parents=True, exist_ok=True)
        for split in splits:
            t0 = time.time()
            samples = [(i, s) for key, i, s in samples_by_split(split, [cfg])]
            if conv is None:
                conv = detect_convention([s for _, s in samples[:probe]])
            msb, rev, flip = conv
            tts_all, aigs, ids, gb_ands = [], [], [], []
            for i, (x, ei, ea, tv, n, m) in samples:
                try:
                    aig, n_and = graph_to_aig(x, ei, ea, n, m, reverse_pis=rev, flip_edges=flip)
                    tts = [truth_from_vector(tv[j], n, msb) for j in range(m)]
                except ValueError:
                    stats["dropped"][f"{split}:parse"] += 1
                    continue
                if aig.simulate() != tts:
                    stats["dropped"][f"{split}:mismatch"] += 1
                    continue
                aig = aig.prune()
                if aig.num_gates > max_gates:
                    stats["dropped"][f"{split}:too_large"] += 1
                    continue
                key = tuple(tts)
                if split == "train":
                    train_tts.add(key)
                elif key in train_tts:
                    stats["dropped"][f"{split}:in_train"] += 1
                    continue
                tts_all.append(tts)
                aigs.append(aig)
                ids.append(i)
                gb_ands.append(n_and)
            if not aigs:
                raise RuntimeError(f"no usable graphs for {cfg}/{split}")
            save_refs(str(cdir / f"{split}.npz"), aigs[0].n, tts_all, aigs, ids,
                      gb_ref_ands=np.asarray(gb_ands, dtype=np.int32))
            sizes = np.array([a.num_gates for a in aigs])
            depths = np.array([a.depth() for a in aigs])
            stats["kept"][split] = {"count": len(aigs), "max_gates": int(sizes.max()),
                                    "mean_gates": float(sizes.mean()), "max_depth": int(depths.max()),
                                    "mean_depth": float(depths.mean()),
                                    "seconds": round(time.time() - t0, 1)}
            print(f"[graphbench] {cfg}/{split}: {stats['kept'][split]}")
        stats["dropped"] = dict(stats["dropped"])
        stats["max_gates_filter"] = max_gates
        with open(cdir / "stats.json", "w") as f:
            json.dump(stats, f, indent=2)
        report["configs"][cfg] = stats
    report["convention"] = {"truth_vector_msb_first": conv[0], "reverse_pi_order": conv[1],
                            "edges_stored_target_to_source": conv[2]}
    with open(Path(out) / "conventions.json", "w") as f:
        json.dump(report["convention"], f, indent=2)
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="datasets/graphbench_raw", help="raw download directory")
    ap.add_argument("--out", default="datasets/graphbench")
    ap.add_argument("--configs", nargs="+", default=["in6_out1"],
                    help="any of in{6,7,8}_out{1,2} (the released spelling 6in_1out also works)")
    ap.add_argument("--max-gates", type=int, default=64)
    ap.add_argument("--source", choices=["raw", "loader"], default="raw")
    ap.add_argument("--url", default=GRAPHBENCH_URL)
    ap.add_argument("--delete-zip", action="store_true")
    ap.add_argument("--splits", nargs="+", choices=SPLITS, default=list(SPLITS),
                    help="splits to convert (the 7/8-input training split needs more memory than a laptop)")
    a = ap.parse_args()
    if a.source == "raw":
        data_dir = download(a.root, a.url)
        fn = lambda split, cfgs: iter_raw(data_dir, split, cfgs)  # noqa: E731
    else:
        fn = lambda split, cfgs: iter_loader(a.root, split, cfgs)  # noqa: E731
    rep = convert(fn, a.out, a.configs, a.max_gates, splits=tuple(a.splits))
    print(json.dumps(rep, indent=2, default=str))
    if a.delete_zip:
        z = Path(a.root) / "chipdesign.zip"
        if z.exists():
            z.unlink()


if __name__ == "__main__":
    main()
