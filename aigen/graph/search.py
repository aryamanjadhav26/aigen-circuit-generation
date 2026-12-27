"""Search on the generator's own grid, with no network. It reads the same exact edit gains the model is
given as feedback, and takes the best edit itself.

* ``steepest_rewire``  from a state, apply the single-wire rewire with the largest gain until none helps;
* ``gate_replace``     the best replacement of a whole gate (both inputs), scored exactly;
* ``search_tables``    random starts for many tables, with restarts.
"""
from __future__ import annotations

import time
from typing import Optional

import numpy as np
import torch

from .grid import (FULL, GridSpec, allowed_mask, count_since, count_snapshot, diagnose, rewire_gains, simulate,
                   uncounted, uniform_sample)

_POP16 = np.array([bin(i).count("1") for i in range(1 << 16)], dtype=np.int64)


def _popcount(v: np.ndarray) -> np.ndarray:
    m = np.uint64(0xFFFF)
    s = [np.uint64(0), np.uint64(16), np.uint64(32), np.uint64(48)]
    return sum(_POP16[((v >> k) & m).astype(np.int64)] for k in s)


def wrong_rows(spec: GridSpec, x: torch.Tensor, cell_on: torch.Tensor, tt: torch.Tensor) -> torch.Tensor:
    _, outs, _ = simulate(spec, x, cell_on)
    return (outs ^ tt).sum((1, 2))


@torch.no_grad()
def steepest_rewire(spec: GridSpec, x: torch.Tensor, cell_on: torch.Tensor, tt: torch.Tensor,
                    frozen: Optional[torch.Tensor] = None, limit: int = 400,
                    generator: Optional[torch.Generator] = None, evals: Optional[torch.Tensor] = None):
    """Returns (x, moves (B,), removed (B,)): each state's best single-wire edit is applied until no edit
    removes a wrong row. Ties are broken at random. Wires in ``frozen`` never change. ``evals`` (B,), if
    given, is incremented by the number of times each state's edit gains were computed exactly."""
    x = x.clone()
    B = x.shape[0]
    moves = torch.zeros(B, dtype=torch.long, device=x.device)
    removed = torch.zeros(B, dtype=torch.long, device=x.device)
    active = torch.arange(B, device=x.device)
    for _ in range(limit):
        if not len(active):
            break
        gains, wrong = rewire_gains(spec, x[active], cell_on[active], tt[active])
        if evals is not None:
            evals[active] += 1
        if frozen is not None:
            gains = gains.masked_fill(frozen[active][:, :, None], 0)
        noisy = gains.float() + torch.rand(gains.shape, device=x.device, generator=generator) * 0.5
        S2 = gains.shape[2]
        top = noisy.flatten(1).argmax(1)
        var, cand = top // S2, top % S2
        best = gains.flatten(1).gather(1, top[:, None])[:, 0]
        go = (best > 0) & (wrong > 0)
        here = active[go]
        x[here, var[go]] = cand[go]
        moves[here] += 1
        removed[here] += best[go]
        active = here
    return x, moves, removed


@torch.no_grad()
def gate_replace(spec: GridSpec, x: torch.Tensor, cell_on: torch.Tensor, tt: torch.Tensor) -> torch.Tensor:
    """One steepest whole-gate replacement per state, in place. A gate's new function only matters on the
    rows it observes, and there it should equal its required value, so every pair of sources is scored
    exactly by bit counts. Returns (B,) bool: the state improved."""
    g = spec.grid
    n, W, S = g.n, g.W, g.num_src
    dg = diagnose(spec, x, cell_on, tt)
    cols, outs, _ = simulate(spec, x, cell_on)
    improved = torch.zeros(x.shape[0], dtype=torch.bool)

    def words(a: torch.Tensor) -> np.ndarray:             # (..., R) bool -> uint64 per item
        packed = np.packbits(a.cpu().numpy().astype(np.uint8), axis=-1, bitorder="little")
        pad = np.zeros(packed.shape[:-1] + (8 - packed.shape[-1],), dtype=np.uint8)
        return np.frombuffer(np.concatenate([packed, pad], -1).tobytes(), dtype=np.uint64).reshape(a.shape[:-1])

    R = cols.shape[-1]
    all_rows = np.uint64((1 << R) - 1)
    for b in range(x.shape[0]):
        if not (outs[b] ^ tt[b]).any():
            continue
        c = words(cols[b])
        lits = np.concatenate([c, ~c & all_rows])
        obs, req = words(dg["obs"][b]), words(dg["req"][b])
        now = dg["fix"][b].sum(1).cpu().numpy()
        best_gain, best_move = 0, None
        for cell in np.flatnonzero(now > 0):
            first = 1 + n + (cell // W) * W                # sources in lower layers, never the constant
            cand = np.concatenate([lits[1:first], lits[S + 1:S + first]])
            ids = np.concatenate([np.arange(1, first) * 2, np.arange(1, first) * 2 + 1])
            bad = _popcount((np.bitwise_and.outer(cand, cand) ^ req[cell]) & obs[cell])
            gain = int(now[cell]) - bad
            j = np.unravel_index(gain.argmax(), gain.shape)
            if gain[j] > best_gain:
                best_gain, best_move = int(gain[j]), (int(cell), int(ids[j[0]]), int(ids[j[1]]))
        if best_move is not None:
            cell, a, c2 = best_move
            x[b, 2 * cell], x[b, 2 * cell + 1] = a, c2
            improved[b] = True
    return improved


def search_tables(spec: GridSpec, tt_bits: np.ndarray, starts: int, seed: int = 0, batch: int = 64,
                  device=None, replace_gates: bool = False, log=None):
    """Random starts for every table. Returns dict of (T, starts) arrays: wrong, moves, removed, and wires
    (T, starts, V). ``replace_gates`` alternates gate replacement and rewiring until neither helps.

    Compute per start, for comparisons at matched compute (equal restarts are not equal compute):
    ``gain_evals`` exact edit-gain computations (each scores every single-wire edit of a state),
    ``gain_candidates`` single-wire edits scored, ``sim_states`` grid states simulated exactly (the
    diagnosis behind the gains simulates one flipped copy per cell), ``replace_evals`` whole-gate
    replacement passes, and ``wall_s`` wall time (a batch's time shared equally by its starts)."""
    device = device or torch.device("cpu")
    tt = torch.from_numpy(np.repeat(tt_bits.astype(bool), starts, axis=0))
    T, N = len(tt_bits), len(tt)
    g = spec.grid
    gen = torch.Generator(device=device).manual_seed(seed)
    wires = np.zeros((N, g.num_vars), dtype=np.int16)
    wrong, moves, removed = (np.zeros(N, dtype=np.int32) for _ in range(3))
    gain_evals, replace_evals = np.zeros(N, dtype=np.int64), np.zeros(N, dtype=np.int64)
    wall, sims, cands = np.zeros(N), np.zeros(N), np.zeros(N)
    for i in range(0, N, batch):
        t0, snap = time.time(), count_snapshot()
        t = tt[i:i + batch].to(device)
        on = torch.ones(len(t), g.L, g.W, dtype=torch.bool, device=device)
        ev = torch.zeros(len(t), dtype=torch.long, device=device)
        x0 = uniform_sample(allowed_mask(spec, on, FULL, False), gen)
        x, m, r = steepest_rewire(spec, x0, on, t, generator=gen, evals=ev)
        if replace_gates:
            for _ in range(100):
                with uncounted():                      # bookkeeping only
                    todo = (wrong_rows(spec, x, on, t) > 0).cpu().numpy()
                replace_evals[i:i + len(t)] += todo
                if not gate_replace(spec, x, on, t).any():
                    break
                x, m2, r2 = steepest_rewire(spec, x, on, t, generator=gen, evals=ev)
                m, r = m + m2 + 1, r + r2
        wires[i:i + len(t)] = x.cpu().numpy()
        gain_evals[i:i + len(t)] = ev.cpu().numpy()
        # simulations and edits scored are shared by the batch's starts in proportion to their gain evaluations
        used = count_since(snap)
        share = gain_evals[i:i + len(t)] / max(int(gain_evals[i:i + len(t)].sum()), 1)
        sims[i:i + len(t)] = used["sim_states"] * share
        cands[i:i + len(t)] = used["gain_candidates"] * share
        wrong[i:i + len(t)] = wrong_rows(spec, x, on, t).cpu().numpy()
        moves[i:i + len(t)], removed[i:i + len(t)] = m.cpu().numpy(), r.cpu().numpy()
        wall[i:i + len(t)] = (time.time() - t0) / len(t)
        if log and (i // batch) % 20 == 0:
            log(f"[search] {i + len(t)}/{N} starts, mean wrong rows {wrong[:i + len(t)].mean():.2f}")
    shape = (T, starts)
    return {"wrong": wrong.reshape(shape), "moves": moves.reshape(shape), "removed": removed.reshape(shape),
            "wires": wires.reshape(shape + (-1,)), "gain_evals": gain_evals.reshape(shape),
            "replace_evals": replace_evals.reshape(shape), "gain_candidates": cands.reshape(shape),
            "sim_states": sims.reshape(shape), "wall_s": wall.reshape(shape)}
