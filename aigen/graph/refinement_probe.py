"""Exact, bounded interventions for E041/E042. No training code imports this module."""
from __future__ import annotations

import itertools

import numpy as np
import torch

from .flow import masked_logits
from .grid import FULL, allowed_mask, rewire_gains, simulate, uniform_sample
from .probe import output_cone


@torch.no_grad()
def step(net, spec, x, guess, tt, k, steps, gen, frozen=None, shared_noise=False):
    """One ordinary sampler step; same RNG consumption as sample_scheduled."""
    g, B = spec.grid, len(x)
    on = torch.ones(B, g.L, g.W, dtype=torch.bool, device=x.device)
    allowed = allowed_mask(spec, on, FULL, False)
    t = torch.full((B,), k / steps, device=x.device)
    budget = torch.full((B,), g.L, dtype=torch.long, device=x.device)
    fb = guess if net.cfg.feedback != "none" else None
    with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=x.device.type == "cuda"):
        logits = net(spec, x, on, tt, t, budget, guess=fb)
    lg = masked_logits(logits, allowed)
    noise_shape = (1, *lg.shape[1:]) if shared_noise else lg.shape
    u = torch.rand(noise_shape, device=x.device, generator=gen).clamp_(1e-10, 1.0)
    draw = (lg - torch.log(-torch.log(u))).argmax(-1)
    rep_shape = (1, x.shape[1]) if shared_noise else x.shape
    rep = torch.rand(rep_shape, device=x.device, generator=gen) < 1.0 / (steps - k)
    if frozen is not None:
        rep = rep & ~frozen
    y = torch.where(rep, draw, x)
    am = lg.argmax(-1)
    if frozen is not None:
        am = torch.where(frozen, x, am)
    return y, am, lg


def outputs(spec, x):
    g = spec.grid
    on = torch.ones(len(x), g.L, g.W, dtype=torch.bool, device=x.device)
    return simulate(spec, x, on)[1]


def shape_stats(spec, x):
    """Structural live size and effective depth, ignoring free inverter edges."""
    g = spec.grid
    dep = torch.zeros(len(x), g.num_src, dtype=torch.long, device=x.device)
    for layer in range(g.L):
        a = x[:, 2 * layer * g.W:2 * (layer + 1) * g.W:2] >> 1
        b = x[:, 2 * layer * g.W + 1:2 * (layer + 1) * g.W:2] >> 1
        dep[:, 1 + g.n + layer * g.W:1 + g.n + (layer + 1) * g.W] = 1 + torch.maximum(
            dep.gather(1, a), dep.gather(1, b))
    depth = dep.gather(1, x[:, 2 * g.L * g.W:] >> 1).max(1).values
    return output_cone(spec, x).sum(1), depth


def _changed_order(base, proposal, lg):
    # A declared selection heuristic, NOT a calibrated probability of functional improvement.
    v = torch.nonzero(base != proposal).flatten()
    score = lg[v, proposal[v]] - lg[v, base[v]]
    return v[torch.argsort(score, descending=True, stable=True)].tolist()


def _states(base, edits):
    arr = base[None].repeat(len(edits), 1)
    flat = [(i, v, c) for i, es in enumerate(edits) for v, c in es]
    if flat:
        idx = torch.tensor(flat, dtype=torch.long, device=base.device)
        arr[idx[:, 0], idx[:, 1]] = idx[:, 2]
    return arr


def _best(spec, base, tt, edits, batch):
    """Exact best among listed sets (no-op first, then singles, then pairs breaks ties)."""
    best, bw = base.clone(), int((outputs(spec, base[None])[0] ^ tt).sum())
    for start in range(0, len(edits), batch):
        xs = _states(base, edits[start:start + batch])
        wrong = (outputs(spec, xs) ^ tt[None]).sum((1, 2))
        j = int(wrong.argmin())
        if int(wrong[j]) < bw:
            best, bw = xs[j].clone(), int(wrong[j])
    return best


@torch.no_grad()
def edit_panel(spec, base, proposal, lg, tt, seed, proposal_cap=16, pool_each=8, sim_batch=256):
    """One state's interventions. Oracle assistance is always labelled; pair searches are bounded.

    Model selection uses logit margin over KEEP on this base graph. The supplied proposal is a complete
    argmax prediction. All candidate effects below are recomputed on base, never reused from feedback.
    """
    g = spec.grid
    on = torch.ones(1, g.L, g.W, dtype=torch.bool, device=base.device)
    legal = allowed_mask(spec, on, FULL, False)[0, :, :2 * g.num_src]
    gains, wrong = rewire_gains(spec, base[None], on, tt[None])
    gain = gains[0]
    alt = legal.clone()
    alt.scatter_(1, base[:, None], False)
    order = _changed_order(base, proposal, lg)
    arms = {"keep": base.clone(), "proposal": proposal.clone()}
    for k in (1, 2):
        y = base.clone()
        for v in order[:k]:
            y[v] = proposal[v]
        arms[f"model_{k}"] = y
    proposal_cpu = proposal.cpu().tolist()
    choices = [(v, proposal_cpu[v]) for v in order[:proposal_cap]]
    # Single-proposal coverage is exhaustive over every changed argmax wire, even when pair enumeration is capped.
    proposed = gain.gather(1, proposal[:, None]).squeeze(1)
    pv = int(proposed.argmax())
    subset_single = base.clone()
    if int(proposed[pv]) > 0:
        subset_single[pv] = proposal[pv]
    arms["subset_1"] = subset_single
    subsets = [[e] for e in choices]
    if int(proposed[pv]) > 0 and pv not in order[:proposal_cap]:
        subsets.append([(pv, proposal_cpu[pv])])
    subsets2 = subsets + [list(p) for p in itertools.combinations(choices, 2)]
    arms["subset_2"] = _best(spec, base, tt, subsets2, sim_batch)
    masked = gain.masked_fill(~alt, -10**6)
    flat = int(masked.flatten().argmax())
    v, c = divmod(flat, gain.shape[1])
    best_gain = int(masked[v, c])
    single = base.clone()
    if best_gain > 0:
        single[v] = c
    arms["single"] = single

    # Deterministic, bounded pool with explicit access to neutral/harmful edits as well as good ones.
    rng = np.random.default_rng(seed)
    val, idx = masked.max(1)
    val_cpu, idx_cpu = val.cpu().numpy(), idx.cpu().numpy()
    best_wires = np.argsort(-val_cpu, kind="stable")
    pool = choices[:pool_each] + [(int(w), int(idx_cpu[w])) for w in best_wires[:pool_each] if val_cpu[w] > -10**6]
    nonpos = torch.nonzero(alt & (gain <= 0)).cpu().numpy()
    if len(nonpos):
        pool += [tuple(map(int, nonpos[i])) for i in rng.choice(len(nonpos), min(pool_each, len(nonpos)), replace=False)]
    pool = list(dict.fromkeys(pool))
    pairs = [list(p) for p in itertools.combinations(pool, 2) if p[0][0] != p[1][0]]
    # Include the global best single so pair >= single; pool alone is not an exhaustive pair oracle.
    pair_edits = [[(v, c)]] if best_gain > 0 else []
    pair_edits += [[e] for e in pool] + pairs
    arms["pair"] = _best(spec, base, tt, pair_edits, sim_batch)
    pool_idx = torch.tensor(pool, dtype=torch.long, device=base.device).reshape(-1, 2)
    pool_gains = gain[pool_idx[:, 0], pool_idx[:, 1]].cpu().tolist()
    nonpositive = {edit for edit, value in zip(pool, pool_gains) if value <= 0}
    cooperative = [es for es in pairs if all(e in nonpositive for e in es)]
    coop = _best(spec, base, tt, cooperative, sim_batch)
    arms["nonpositive_pair"] = coop
    random = base.clone()
    wires = torch.nonzero(alt.any(1)).flatten().cpu().numpy()
    for w in rng.choice(wires, min(2, len(order), len(wires)), replace=False):
        candidates = torch.nonzero(alt[int(w)]).flatten().cpu().numpy()
        random[int(w)] = int(rng.choice(candidates))
    arms["random_2"] = random
    info = {"available_single": float(best_gain > 0), "proposal_edits": len(order),
            "subset_pool": len(choices), "pair_pool": len(pool), "pairs_tested": len(pairs),
            "nonpositive_pairs_tested": len(cooperative), "wrong_before": int(wrong[0])}
    return arms, info


def transition_stats(spec, base, states, tt):
    """Functional improvement, newly broken/corrected rows, and structural size/depth for each arm."""
    err0 = outputs(spec, base[None])[0] ^ tt
    names = list(states)
    xs = torch.stack([states[n] for n in names])
    err = outputs(spec, xs) ^ tt[None]
    size, depth = shape_stats(spec, xs)
    out = {}
    for j, name in enumerate(names):
        out[name] = {"wrong": int(err[j].sum()), "gain": int(err0.sum() - err[j].sum()),
                     "broken": int((~err0 & err[j]).sum()), "fixed": int((err0 & ~err[j]).sum()),
                     "edits": int((xs[j] != base).sum()), "size": int(size[j]), "depth": int(depth[j])}
    return out


def clamp_mask(spec, damaged, output, internal):
    """Freeze every undamaged grid wire (including spare cells), output pointer independently."""
    fz = torch.zeros(spec.grid.num_vars, dtype=torch.bool)
    if internal:
        fz[:2 * spec.LW] = True
        for c in damaged:
            fz[2 * c:2 * c + 2] = False
    fz[2 * spec.LW:] = output
    return fz


def semantic_survival(spec, ref, start, final, damaged):
    """Unique nontrivial reference-cone functions, modulo complement.

    Only functions present anywhere at the damaged start are eligible: losses caused by initial
    damage are NOT attributed to the continuation. Cells in the deliberately damaged set are excluded.
    """
    return semantic_survival_batch(spec, ref[None], start[None], final[None], [damaged])[0]


def semantic_survival_batch(spec, refs, starts, finals, damaged):
    """Batched simulation; the same semantic definition as semantic_survival."""
    g, B = spec.grid, len(refs)
    xs = torch.cat([refs, starts, finals])
    on = torch.ones(3 * B, g.L, g.W, dtype=torch.bool, device=xs.device)
    cols = simulate(spec, xs, on)[0].cpu().numpy()
    cone = output_cone(spec, xs).cpu().numpy()

    def key(col):
        a, b = np.packbits(col).tobytes(), np.packbits(~col).tobytes()
        return min(a, b)

    trivial = {key(c) for c in cols[0, :1 + g.n]}
    result = []
    for j in range(B):
        start_funcs = {key(c) for c in cols[B + j, 1 + g.n:]}
        final_funcs = {key(c) for c in cols[2 * B + j, 1 + g.n:]}
        wanted = {key(cols[j, 1 + g.n + c]) for c in np.flatnonzero(cone[j]) if c not in damaged[j]} - trivial
        eligible = wanted & start_funcs
        final_cone = {key(cols[2 * B + j, 1 + g.n + c]) for c in np.flatnonzero(cone[2 * B + j])}
        result.append({"eligible": len(eligible), "pre_damage_functions": len(wanted),
                       "grid_survival": len(eligible & final_funcs) / len(eligible) if eligible else float("nan"),
                       "cone_survival": len(eligible & final_cone) / len(eligible) if eligible else float("nan")})
    return result
