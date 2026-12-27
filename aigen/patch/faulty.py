"""Training and evaluation of the patch decoder on faulty-state windows (E073, E088; built by
scripts/build_faulty_bank.py).

* ``faulty_hole(bank, i)``: the record's hole, rebuilt from its parent (the live AIG of a faulty grid state) with
  grid layers as levels (``propose.hole_from_aig``); the requirement is the unified one against the target.
* ``MixedBatches``: training batches drawn from a correct-parent bank (E064's sampler, several parents) and a faulty
  bank at a fixed ratio; an example's source is drawn per example. Faulty records are drawn uniformly over states,
  then over that state's trainable records (an improving set exists), with the record's budget k as the decoder's
  gate budget. The batch of step s is a function of (seed, s) only, so a resumed run sees the same stream.
* ``evaluate_faulty``: per window, the local cost ``got`` of the greedy patch and of each of K proposals after
  installing them in the AIG and simulating exactly; ``best@1`` (got = best), ``improve@1`` (got < cur) and
  ``capture@K`` ((cur - min over the first K of got) / (cur - best), floored at 0, capped at 1; the share of windows
  where a proposal beats the teacher is kept). Malformed proposals count as no change. Inference options ``plain``,
  ``rules``, ``complete`` (``propose.apply_rules``) are applied to the same decoded proposals. Controls: random legal
  patches of the budget, the exhaustive best of at most one gate over every available signal, and timings.
"""
from __future__ import annotations

import time
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from ..aig import AIG
from .holes import MAX_GATES, NEW, Hole, canonical, enumerate_best
from .model import actions_to_patch, collate, featurize, patch_actions
from .propose import apply_rules, hole_from_aig, installed_cost, well_formed
from .train import PatchBatches, stored_patches, to_dev


def parent_of(bank, pid: int) -> AIG:
    g = int(bank["p_ng"][pid])
    n = int(bank["meta"]["n"])
    return AIG(n, [tuple(int(x) for x in r) for r in bank["p_gates"][pid, :g]], [int(bank["p_out"][pid])])


def faulty_hole(bank, i: int) -> Hole:
    pid = int(bank["h_parent"][i])
    aig = parent_of(bank, pid)
    lev = [int(v) for v in bank["p_lev"][pid] if v >= 0]
    L = int(bank["meta"]["depth_limit"])
    tt = int(bank["p_tt"][pid])
    if int(bank["h_cell"][i]) < 0:
        return hole_from_aig(aig, tt, None, lev, L, L)
    root = aig.n + 1 + int(bank["h_window"][i, 0])
    return hole_from_aig(aig, tt, root, lev, int(bank["h_bound"][i]), L)


def trainable(bank, budgets: Sequence[int]) -> np.ndarray:
    return np.flatnonzero(~bank["h_noimp"] & (bank["h_np"] > 0) & np.isin(bank["h_k"], list(budgets)))


class FaultySampler:
    def __init__(self, bank, budgets):
        idx = trainable(bank, budgets)
        by_state: Dict[int, list] = {}
        for i in idx:
            by_state.setdefault(int(bank["h_parent"][i]), []).append(int(i))
        self.states = np.array(sorted(by_state))
        self.by_state = {s: np.array(v) for s, v in by_state.items()}
        self.n_holes = int(len(idx))

    def draw(self, rng) -> int:
        s = int(self.states[rng.integers(len(self.states))])
        v = self.by_state[s]
        return int(v[rng.integers(len(v))])


class MixedBatches(torch.utils.data.IterableDataset):
    """Batches from ``correct`` (a hole bank of correct parents, or None) and ``faulty`` banks at ratio
    ``mix = {correct: p, faulty: 1 - p}``."""

    def __init__(self, cfg: dict, T: int, start_step: int, correct=None, faulty=None, slots: int = MAX_GATES):
        self.cfg, self.T, self.start, self.slots = cfg, T, start_step, slots
        mix = cfg.get("mix", {"faulty": 1.0})
        self.p_correct = float(mix.get("correct", 0.0))
        self.correct, self.faulty = correct, faulty
        if self.p_correct > 0:
            if correct is None:
                raise ValueError("mix asks for correct-parent holes but no correct bank was given")
            self.cs = PatchBatches(correct, {**cfg, "parents": cfg.get("parents", "multi")}, T, start_step).sampler
            self.cn, self.cD = int(correct["meta"]["n"]), int(correct["meta"]["depth_limit"])
        if self.p_correct < 1:
            if faulty is None:
                raise ValueError("mix asks for faulty windows but no faulty bank was given")
            self.fs = FaultySampler(faulty, cfg["sizes"])

    def describe(self):
        parts = []
        if self.p_correct > 0:
            parts.append(f"correct {self.p_correct:.2f} ({self.cs.n_holes} holes)")
        if self.p_correct < 1:
            parts.append(f"faulty {1 - self.p_correct:.2f} ({self.fs.n_holes} windows, {len(self.fs.states)} states)")
        return "mix " + ", ".join(parts)

    def batch(self, step: int):
        from .train import hole_obj
        rng = np.random.default_rng([int(self.cfg["seed"]), int(step)])
        B = int(self.cfg["batch_size"])
        items = []
        for _ in range(B):
            if rng.random() < self.p_correct:
                i = self.cs.draw(rng)
                h = hole_obj(self.correct, i, self.cn, self.cD)
                items.append((h, h.size, stored_patches(self.correct, i)))
            else:
                i = self.fs.draw(rng)
                items.append((faulty_hole(self.faulty, i), int(self.faulty["h_k"][i]), stored_patches(self.faulty, i)))
        specs = [(h.care, h.req) for h, _, _ in items]
        if self.cfg.get("spec") == "shuffled":
            perm = rng.permutation(len(items))
            specs = [specs[p] for p in perm]
        exs, tg = [], []
        for (h, k, pats), (c, r) in zip(items, specs):
            e = featurize(h, self.T, c, r, kmax=k, slots=self.slots)
            if self.cfg["loss"] == "single":
                pats = pats[:1]
            elif self.cfg["loss"] == "set":
                cap = int(self.cfg.get("set_sample", 16))
                if len(pats) > cap:
                    pick = rng.choice(len(pats), size=cap, replace=False)
                    pats = [pats[q] for q in sorted(pick)]
            else:
                raise ValueError(self.cfg["loss"])
            exs.append(e)
            tg.append([patch_actions(p, e, self.T, self.slots) for p in pats])
        return collate(exs, tg, self.T, self.slots)

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        w, nw = (wi.id, wi.num_workers) if wi else (0, 1)
        step = self.start + w
        while True:
            yield self.batch(step)
            step += nw


def faulty_tokens(bank) -> int:
    """Token cap covering every window of a faulty bank (root token, inputs, the other live gates, the buffer)."""
    return 1 + int(bank["meta"]["n"]) + int(bank["p_ng"].max(initial=0)) + 1


# ---------------------------------------------------------------------------------------------- evaluation
def random_patch(h: Hole, k: int, rng) -> Optional[tuple]:
    """A random depth-legal patch of exactly ``k`` gates (a chain over random available signals), or None."""
    sig = list(h.avail)
    if len(sig) < 2:
        return None
    for _ in range(20):
        gates = []
        prev = None
        for j in range(k):
            a = 2 * int(sig[rng.integers(len(sig))]) + int(rng.integers(2))
            if prev is None:
                b = 2 * int(sig[rng.integers(len(sig))]) + int(rng.integers(2))
            else:
                b = prev ^ int(rng.integers(2))
            gates.append((a, b))
            prev = 2 * (NEW + j)
        p = (tuple(gates), 2 * (NEW + k - 1) + int(rng.integers(2)))
        if well_formed(h, p):
            return p
    return None


def got_costs(h: Hole, patches: List, cur: int) -> List[int]:
    """Local cost after installing each patch (exact simulation); a malformed one leaves the root as it is."""
    base = (h.aig.simulate()[0] ^ h.tt).bit_count()
    out = []
    for p in patches:
        g = None
        if p is not None and well_formed(h, p):
            g = installed_cost(h, p, base)
        out.append(cur if g is None else g)
    return out


def capture(cur: int, best: int, got_min: int) -> float:
    if cur <= best:
        return float("nan")
    return float(min(1.0, max(0.0, (cur - got_min) / (cur - best))))


def evaluate_faulty(net, bank, holes: np.ndarray, spec: str, Ks: Sequence[int], batch: int, seed: int, device,
                    options: Sequence[str] = ("plain",), random_floor: int = 0, one_gate: bool = False,
                    prune: int = 24, timing: bool = False, log=print) -> Dict[str, np.ndarray]:
    """Per record (window, budget): ``cur``, ``best``, and per option ``<opt>__got1`` (greedy), ``<opt>__gotK`` (best
    of the first K proposals after the option's filtering), ``<opt>__malformed``, ``<opt>__gates1``; ``rand__got`` (best
    of ``random_floor`` random patches), ``onegate__got``; ``dec_secs`` (decoding time per window for max K
    proposals), ``teacher_secs`` (the bank's enumeration time per root)."""
    T = net.T
    Kmax = max(Ks)
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device=device).manual_seed(seed)
    H = len(holes)
    res = {"cur": bank["h_cur"][holes].astype(np.int32), "best": bank["h_best"][holes].astype(np.int32),
           "dec_secs": np.zeros(H, np.float32), "teacher_secs": bank["h_secs"][holes].astype(np.float32)}
    for o in options:
        res[f"{o}__got1"] = np.zeros(H, np.int32)
        res[f"{o}__malformed1"] = np.zeros(H, np.int8)
        res[f"{o}__gates1"] = np.full(H, -1, np.int8)
        res[f"{o}__evaluated"] = np.zeros(H, np.int16)
        for K in Ks:
            res[f"{o}__got{K}"] = np.zeros(H, np.int32) if K != 1 else res[f"{o}__got1"]
    if random_floor:
        res["rand__got"] = np.zeros(H, np.int32)
    if one_gate:
        res["onegate__got"] = np.zeros(H, np.int32)
    t0 = time.time()
    for s in range(0, H, batch):
        idx = holes[s:s + batch]
        hs = [faulty_hole(bank, int(i)) for i in idx]
        ks = [int(bank["h_k"][i]) for i in idx]
        specs = [(h.care, h.req) for h in hs]
        if spec == "shuffled":
            perm = rng.permutation(len(hs))
            specs = [specs[p] for p in perm]
        need = max(1 + h.aig.n + h.aig.num_gates for h in hs)
        if need > net.T:
            net.set_tokens(need)
            T = net.T
        exs = [featurize(h, T, c, r, kmax=k, slots=net.S) for h, (c, r), k in zip(hs, specs, ks)]
        b = to_dev(collate(exs, None, T, net.S), device)
        td = time.perf_counter()
        g = net.decode(b, 0)
        smp = net.decode(b, Kmax - 1, generator=gen) if Kmax > 1 else None
        if device.type == "cuda":
            torch.cuda.synchronize()
        dsec = (time.perf_counter() - td) / max(1, len(idx))
        for q, (h, e) in enumerate(zip(hs, exs)):
            j = s + q
            res["dec_secs"][j] = dsec
            cur = int(res["cur"][j])
            dec = [actions_to_patch(g[q, 0].tolist(), e, T, net.S)]
            if smp is not None:
                dec += [actions_to_patch(smp[q, r].tolist(), e, T, net.S) for r in range(Kmax - 1)]
            for o in options:
                if o == "plain":
                    kept = [(p, None) for p in dec]
                    got = got_costs(h, dec, cur)
                    res[f"{o}__malformed1"][j] = int(dec[0] is None or not well_formed(h, dec[0]))
                    first = dec[0]
                    for K in Ks:
                        res[f"{o}__got{K}"][j] = min(got[:K])
                else:
                    # the option filters the same decoded list; the first K decoded proposals feed capture@K
                    got1 = None
                    first = None
                    for K in Ks:
                        kept = apply_rules(h, dec[:K], o, prune=prune)
                        gk = got_costs(h, [p for p, _ in kept], cur) if kept else [cur]
                        res[f"{o}__got{K}"][j] = min(gk)
                        if K == min(Ks):
                            got1, first = gk[0], (kept[0][0] if kept else None)
                            res[f"{o}__evaluated"][j] = len(kept)
                    res[f"{o}__malformed1"][j] = int(first is None)
                    if 1 not in Ks:
                        res[f"{o}__got1"][j] = got1
                if first is not None and well_formed(h, first):
                    res[f"{o}__gates1"][j] = len(canonical(*first)[0])
            if random_floor:
                rp = [random_patch(h, ks[q], rng) for _ in range(random_floor)]
                res["rand__got"][j] = min(got_costs(h, rp, cur))
            if one_gate:
                bs = enumerate_best(h, 1, keep=1, signals=None, rng=rng)
                res["onegate__got"][j] = min(cur, bs.min_cost[1])
        if (s // batch) % 20 == 0:
            log(f"[eval] {min(s + batch, H)}/{H} windows ({time.time() - t0:.0f}s)")
    return res


def summarize(res: Dict[str, np.ndarray], o: str, K: int) -> Dict[str, np.ndarray]:
    """Per-window best@1, improve@1 / improve@K and capture@K for option ``o``."""
    cur, best = res["cur"].astype(float), res["best"].astype(float)
    got1 = res[f"{o}__got1"].astype(float)
    gotK = res[f"{o}__got{K}"].astype(float)
    cap = np.array([capture(c, b, g) for c, b, g in zip(cur, best, gotK)])
    return {"best1": (got1 <= best).astype(float), "improve1": (got1 < cur).astype(float),
            f"improve{K}": (gotK < cur).astype(float), f"capture{K}": cap,
            f"beats_teacher{K}": (gotK < best).astype(float)}
