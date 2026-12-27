"""Hole banks for E061-E063: parent realizations, holes, requirements and verified patch sets.

A bank is one ``.npz`` with parent circuits (``p_*`` arrays) and holes (``h_*`` arrays):

* parents: ``p_gates`` (P, Gmax, 2) AIGER fan-ins, ``p_ng`` gates, ``p_out`` output literal, ``p_tt`` table,
  ``p_row`` row in the reference file, ``p_cls`` NPN class, ``p_real`` realization index (0 = the stored
  reference; others index ``meta["scripts"]``).
* holes: ``h_parent``, ``h_window`` (H, 3) gate indices padded with -1 (root = last real entry), ``h_size``,
  ``h_care``/``h_req`` (uint64 tables), ``h_bound``, ``h_ndist`` (distinct valid patches, -1 = more than the
  exact limit), ``h_raw``, ``h_rand`` (random legal window-size patch success rate), ``h_found`` (reference
  found by the enumerator), ``h_refok`` (reference verifies after installation), and the training patch set:
  ``h_pg`` (H, M, 3, 2) operand codes (int16, -1 pad), ``h_pr`` (H, M) roots, ``h_np`` (H,) set size. The
  reference is always entry 0 of its set.
"""
from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Optional, Sequence

import numpy as np

from ..aig import AIG
from ..data.store import load_refs, row_aig, row_tts
from .holes import MAX_GATES, enumerate_patches, make_hole, verify, windows

PAD = -1
MAX_DECOYS = 3


def gate_function_key(aig: AIG) -> frozenset:
    """Structural identity used for 'distinct realization': the set of internal gate functions (up to
    complement)."""
    from ..aig import full_mask
    m = full_mask(aig.n)
    vals = aig.simulate_vars()
    return frozenset(min(vals[aig.gate_var(k)], vals[aig.gate_var(k)] ^ m) for k in range(aig.num_gates))


def synth_chunk(args):
    tts, script, n = args
    from .. import abc
    try:
        return abc.synthesize([[int(t)] for t in tts], n, script, timeout=3600)
    except Exception:                                          # one failing chunk must not kill the bank
        return [None] * len(tts)


def synthesize_all(tts: Sequence[int], n: int, script: str, workers: int, chunk: int = 512) -> List[Optional[AIG]]:
    jobs = [(list(tts[i:i + chunk]), script, n) for i in range(0, len(tts), chunk)]
    out: List[Optional[AIG]] = []
    if workers <= 1:
        for j in jobs:
            out.extend(synth_chunk(j))
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for res in ex.map(synth_chunk, jobs):
                out.extend(res)
    return out


def pick_realizations(stored: AIG, tt: int, alternatives: Sequence[Optional[AIG]], max_real: int,
                      depth_limit: int, exclude: Sequence[frozenset] = ()) -> List[tuple]:
    """[(realization index, aig)], the stored reference first, then alternatives whose gate-function sets
    differ from every kept one (and from ``exclude``), verified exact and within depth."""
    keep = [(0, stored)]
    keys = [gate_function_key(stored)] + list(exclude)
    for i, a in enumerate(alternatives):
        if len(keep) >= max_real:
            break
        if a is None:
            continue
        a = a.prune()
        if a.num_gates == 0 or a.depth() > depth_limit or a.m != 1 or a.simulate()[0] != tt:
            continue
        k = gate_function_key(a)
        if k in keys:
            continue
        keys.append(k)
        keep.append((i + 1, a))
    return keep


def select_windows(parents: List[dict], hps: Optional[int], cap: Optional[int], seed: int) -> List[List[tuple]]:
    """Windows to enumerate per parent: all of them, or up to ``hps`` random ones per size; then, if ``cap``
    is set and exceeded, a uniform random subset of all selected windows (before any enumeration)."""
    rng = np.random.default_rng(seed)
    sel = []
    for p in parents:
        by_size: Dict[int, list] = {}
        for w in windows(p["aig"], MAX_GATES):
            by_size.setdefault(len(w), []).append(w)
        chosen = []
        for s, lst in sorted(by_size.items()):
            if hps is not None and len(lst) > hps:
                lst = [lst[i] for i in sorted(rng.choice(len(lst), size=hps, replace=False))]
            chosen += lst
        sel.append(chosen)
    total = sum(len(x) for x in sel)
    if cap is not None and total > cap:
        flat = [(i, w) for i, ws in enumerate(sel) for w in ws]
        pick = set(rng.choice(len(flat), size=cap, replace=False).tolist())
        sel = [[] for _ in parents]
        for k, (i, w) in enumerate(flat):
            if k in pick:
                sel[i].append(w)
    return sel


def orphans(aig: AIG, window: Sequence[int], avail: Sequence[int]) -> int:
    """Available gates left with no reader once the window is erased (in the circuit as given)."""
    from .holes import readers_of
    rd = readers_of(aig)
    base = aig.n + 1
    wv = {base + g for g in window}
    outs = {o >> 1 for o in aig.outputs}
    return sum(1 for v in avail if v >= base and v not in outs and rd[v] and all(base + k in wv for k in rd[v]))


def add_decoys(aig: AIG, gates: Sequence[Sequence[int]]) -> AIG:
    """The circuit with dead decoy gates appended (they read existing signals; nothing reads them)."""
    return AIG(aig.n, list(aig.gates) + [tuple(int(x) for x in g) for g in gates], list(aig.outputs))


def draw_decoys(h, rng, k: int) -> List[tuple]:
    """k decoy AND gates over two distinct available signals of level < the hole's depth bound (so they look
    like plausible patch inputs), random polarities."""
    cands = [v for v in h.avail if h.levels[v] < max(h.bound, 1)]
    if len(cands) < 2:
        return []
    out = []
    for _ in range(k):
        a, b = rng.choice(cands, size=2, replace=False)
        out.append((2 * int(a) + int(rng.integers(2)), 2 * int(b) + int(rng.integers(2))))
    return out


def hole_records(task):
    """Worker: holes of one chunk of parents. task = (parents [(pid, gates, out, tt, windows)], n,
    depth_limit, keep, exact_limit, seed, decoys) with decoys None or (min, max) per hole."""
    parents, n, depth_limit, keep, exact_limit, seed, decoys = task
    rng = np.random.default_rng(seed)
    recs = []
    for pid, gates, out, tt, ws in parents:
        aig = AIG(n, [tuple(g) for g in gates], [out])
        for w in ws:
            h0 = make_hole(aig, tt, tuple(w), depth_limit)
            if h0.care == 0:
                continue
            orph = orphans(aig, w, h0.avail)
            dec = []
            if decoys:
                dec = draw_decoys(h0, rng, int(rng.integers(decoys[0], decoys[1] + 1)))
            h = make_hole(add_decoys(aig, dec), tt, tuple(w), depth_limit) if dec else h0
            t0 = time.time()
            e = enumerate_patches(h, keep=keep, exact_limit=exact_limit, rng=rng)
            ref = h.reference()
            ref_ok = verify(h, ref)[0]
            pats = [ref] + [p for p in e.patches if p != ref]
            recs.append(dict(parent=pid, window=tuple(w), size=len(w), care=h.care, req=h.req, bound=h.bound,
                             ndist=e.n_distinct, raw=e.raw_valid, rand=e.rand_rate, found=bool(e.ref_found),
                             refok=bool(ref_ok), patches=pats[:keep], secs=time.time() - t0, orph=orph,
                             decoys=dec))
    return recs


def pack_holes(recs: List[dict], M: int) -> Dict[str, np.ndarray]:
    """Records -> hole arrays (also valid for zero records)."""
    H = len(recs)
    win = np.full((H, MAX_GATES), PAD, np.int16)
    pg = np.full((H, M, MAX_GATES, 2), PAD, np.int16)
    pr = np.full((H, M), PAD, np.int16)
    npat = np.zeros(H, np.int16)
    dec = np.full((H, MAX_DECOYS, 2), PAD, np.int32)
    for i, r in enumerate(recs):
        win[i, :len(r["window"])] = r["window"]
        for k, g in enumerate(r.get("decoys", [])):
            dec[i, k] = g
        ps = r["patches"][:M]
        npat[i] = len(ps)
        for j, (gates, root) in enumerate(ps):
            pr[i, j] = root
            for k, (a, b) in enumerate(gates):
                pg[i, j, k] = (a, b)
    return dict(
        h_parent=np.array([r["parent"] for r in recs], np.int64), h_window=win,
        h_size=np.array([r["size"] for r in recs], np.int8),
        h_care=np.array([r["care"] for r in recs], np.uint64), h_req=np.array([r["req"] for r in recs], np.uint64),
        h_bound=np.array([r["bound"] for r in recs], np.int8), h_ndist=np.array([r["ndist"] for r in recs], np.int32),
        h_raw=np.array([r["raw"] for r in recs], np.int64), h_rand=np.array([r["rand"] for r in recs], np.float32),
        h_found=np.array([r["found"] for r in recs], bool), h_refok=np.array([r["refok"] for r in recs], bool),
        h_secs=np.array([r["secs"] for r in recs], np.float32), h_pg=pg, h_pr=pr, h_np=npat,
        h_orph=np.array([r.get("orph", -1) for r in recs], np.int8), h_decoy=dec)


def pack_parents(parents: List[dict]) -> Dict[str, np.ndarray]:
    P = len(parents)
    G = max([1] + [len(p["aig"].gates) for p in parents])
    gates = np.full((P, G, 2), PAD, np.int32)
    for i, p in enumerate(parents):
        if p["aig"].gates:
            gates[i, :len(p["aig"].gates)] = p["aig"].gates
    return dict(p_gates=gates, p_ng=np.array([len(p["aig"].gates) for p in parents], np.int32),
                p_out=np.array([p["aig"].outputs[0] for p in parents], np.int32),
                p_tt=np.array([p["tt"] for p in parents], np.uint64),
                p_row=np.array([p["row"] for p in parents], np.int64),
                p_cls=np.array([p["cls"] for p in parents], np.int64),
                p_real=np.array([p["real"] for p in parents], np.int8))


def build_holes(parents: List[dict], n: int, depth_limit: int, hps: Optional[int], keep: int, exact_limit: int,
                seed: int, workers: int, parts_dir: str, tag: str, chunk: int = 200, cap: Optional[int] = None,
                decoys: Optional[Sequence[int]] = None, log=print) -> Dict[str, np.ndarray]:
    """Hole arrays of every parent, built in resumable chunks (``parts_dir/<tag>_<i>.npz``). Window selection is
    deterministic in ``seed``, so a resumed run picks the same windows."""
    os.makedirs(parts_dir, exist_ok=True)
    sel = select_windows(parents, hps, cap, seed)
    log(f"[bank] {tag}: {sum(len(x) for x in sel)} windows selected")
    tasks = []
    for i in range(0, len(parents), chunk):
        ps = [(pid, p["aig"].gates, p["aig"].outputs[0], p["tt"], sel[pid]) for pid, p in
              enumerate(parents[i:i + chunk], start=i)]
        tasks.append((i // chunk, (ps, n, depth_limit, keep, exact_limit, seed * 100003 + i,
                                   tuple(decoys) if decoys else None)))
    part = lambda k: os.path.join(parts_dir, f"{tag}_{k}.npz")
    todo = [t for t in tasks if not os.path.exists(part(t[0]))]
    log(f"[bank] {tag}: {len(parents)} parents, {len(tasks)} chunks, {len(todo)} to do")
    t0 = time.time()

    def save(k, recs):
        np.savez_compressed(part(k) + ".tmp.npz", **pack_holes(recs, keep))
        os.replace(part(k) + ".tmp.npz", part(k))

    if workers <= 1:
        for k, t in todo:
            save(k, hole_records(t))
    else:
        from concurrent.futures import as_completed
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(hole_records, t): k for k, t in todo}
            for done, f in enumerate(as_completed(futs), 1):
                save(futs[f], f.result())
                if done % 20 == 0 or done == len(todo):
                    log(f"[bank] {tag}: {done}/{len(todo)} chunks ({time.time() - t0:.0f}s)")
    if not tasks:
        return pack_holes([], keep)
    arrs = []
    for k, _ in tasks:
        with np.load(part(k)) as z:
            arrs.append({x: z[x] for x in z.files})
    return {x: np.concatenate([a[x] for a in arrs]) for x in arrs[0]}


def save_bank(path: str, parents: List[dict], holes: Dict[str, np.ndarray], meta: dict) -> None:
    arr = {**pack_parents(parents), **holes}
    np.savez_compressed(path + ".tmp.npz", meta=json.dumps(meta), **arr)
    os.replace(path + ".tmp.npz", path)


def load_bank(path: str) -> Dict[str, np.ndarray]:
    with np.load(path) as z:
        d = {k: z[k] for k in z.files}
    d["meta"] = json.loads(str(d["meta"]))
    return d


def hole_decoys(bank: Dict[str, np.ndarray], i: int) -> List[tuple]:
    if "h_decoy" not in bank:
        return []
    return [(int(a), int(b)) for a, b in bank["h_decoy"][i] if a >= 0]


def parent_aig(bank: Dict[str, np.ndarray], pid: int, n: int) -> AIG:
    g = int(bank["p_ng"][pid])
    return AIG(n, [tuple(int(x) for x in r) for r in bank["p_gates"][pid, :g]], [int(bank["p_out"][pid])])


def bank_stats(bank: Dict[str, np.ndarray], sizes=(1, 2, 3)) -> dict:
    """Per size: holes, distinct-patch bins, reference checks, random success, timing."""
    out = {}
    for s in list(sizes) + ["2-3"]:
        sel = bank["h_size"] == s if s != "2-3" else np.isin(bank["h_size"], [2, 3])
        nd = bank["h_ndist"][sel]
        if not sel.any():
            continue
        out[str(s)] = {
            "holes": int(sel.sum()),
            "one_patch": float(np.mean(nd == 1)), "2-8": float(np.mean((nd >= 2) & (nd <= 8))),
            "9-256": float(np.mean((nd >= 9) & (nd <= 256))), "more_or_truncated": float(np.mean((nd > 256) | (nd < 0))),
            "at_least_two": float(np.mean((nd >= 2) | (nd < 0))),
            "median_distinct": float(np.median(np.where(nd < 0, 10 ** 6, nd))),
            "ref_found": float(bank["h_found"][sel].mean()), "ref_verifies": float(bank["h_refok"][sel].mean()),
            "random_success": float(bank["h_rand"][sel].mean()),
            "secs_per_hole": float(bank["h_secs"][sel].mean()),
        }
    return out
