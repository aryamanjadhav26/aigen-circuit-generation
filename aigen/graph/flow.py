"""Discrete flow matching over grid wires: uniform source, kappa(t) = t, Euler keep/resample
sampler (the prior project's layered recipe, docs/prior_work_handoff.md §3).

Training: each real variable keeps its reference value with probability t and otherwise
takes a uniform draw from its allowed set; the network predicts the reference value of
every variable. The two slots of a cell are an unordered pair, so the loss takes the
better of the two slot assignments.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

from .grid import GridSpec, allowed_mask, rewire_gains, simulate, uncounted, uniform_sample
from .schedule import replace_prob

NEG = -1e9


def masked_logits(logits: torch.Tensor, allowed: torch.Tensor) -> torch.Tensor:
    return logits.float().masked_fill(~allowed, NEG)


def corrupt(x1, allowed, t, generator: Optional[torch.Generator] = None):
    keep = torch.rand(x1.shape, device=x1.device, generator=generator) < t[:, None]
    return torch.where(keep, x1, uniform_sample(allowed, generator))


def wire_loss(spec: GridSpec, logits, allowed, x1, cell_on, touched: Optional[torch.Tensor] = None):
    """Mean NLL over real variables, swap-invariant over each cell's two slots.

    ``touched`` (B, V) marks variables the corruption changed (edit-shaped noise). Then the loss is the
    average of the mean NLL over changed units (cells with a changed slot, changed outputs) and over unchanged
    ones, so the few edited wires are not drowned by copying (docs/edit_noise/README.md, decision 7)."""
    LW, B = spec.LW, x1.shape[0]
    logp = F.log_softmax(masked_logits(logits, allowed), -1)
    lg_a, lg_b = logp[:, 0:2 * LW:2], logp[:, 1:2 * LW:2]
    xa, xb = x1[:, 0:2 * LW:2], x1[:, 1:2 * LW:2]
    pick = lambda lp, x: -lp.gather(2, x[:, :, None]).squeeze(2)          # noqa: E731
    straight = pick(lg_a, xa) + pick(lg_b, xb)
    swapped = pick(lg_a, xb) + pick(lg_b, xa)
    pair = torch.minimum(straight, swapped)
    on = cell_on.reshape(B, LW).float()
    out = -logp[:, 2 * LW:].gather(2, x1[:, 2 * LW:, None]).squeeze(2)
    nvar = 2 * on.sum() + out.numel()
    extra = {}
    if touched is None:
        loss = ((pair * on).sum() + out.sum()) / nvar
    else:
        tc = (touched[:, 0:2 * LW:2] | touched[:, 1:2 * LW:2]).float() * on
        to = touched[:, 2 * LW:].float()
        n_t = tc.sum() + to.sum()
        n_u = (on - tc).sum() + (1 - to).sum()
        l_t = ((pair * tc).sum() + (out * to).sum()) / n_t.clamp(min=1)
        l_u = ((pair * (on - tc)).sum() + (out * (1 - to)).sum()) / n_u.clamp(min=1)
        loss = 0.5 * l_t + 0.5 * l_u if n_t > 0 and n_u > 0 else (l_t if n_t > 0 else l_u)
        extra = {"ce_changed": l_t.item(), "ce_unchanged": l_u.item(), "changed_share": (n_t / (n_t + n_u)).item()}
    with torch.no_grad():
        am = logp.argmax(-1)
        ok_a, ok_b = am[:, 0:2 * LW:2], am[:, 1:2 * LW:2]
        cell_ok = ((ok_a == xa) & (ok_b == xb)) | ((ok_a == xb) & (ok_b == xa))
        cell_ok = cell_ok | ~cell_on.reshape(B, LW)
        out_ok = am[:, 2 * LW:] == x1[:, 2 * LW:]
        wire_acc = (((cell_ok & cell_on.reshape(B, LW)).float().sum() * 2 + out_ok.float().sum()) / nvar).item()
        circuit_acc = (cell_ok.all(1) & out_ok.all(1)).float().mean().item()
        if touched is not None:
            hit = torch.cat([cell_ok.float() * tc, out_ok.float() * to], 1).sum()
            extra["acc_changed"] = (hit / n_t.clamp(min=1)).item()
            keep = torch.cat([cell_ok.float() * (on - tc), out_ok.float() * (1 - to)], 1).sum()
            extra["acc_unchanged"] = (keep / n_u.clamp(min=1)).item()
    return loss, {"wire_ce": loss.item(), "wire_acc": wire_acc, "circuit_acc": circuit_acc, **extra}


def fix_reward(spec: GridSpec, logits, allowed, guess, cell_on, tt):
    """(B,) expected share of rows gained per wire, if each wire of ``guess`` alone were redrawn
    from the model's prediction. Every wire's edits are scored exactly, so maximising this rewards
    probability on rewires that fix the guess and penalises rewires that break it, with no
    reference circuit. It is exact for one edit at a time, not for several together."""
    with torch.no_grad():
        gains, _ = rewire_gains(spec, guess, cell_on, tt)
    p = F.softmax(masked_logits(logits, allowed), -1)[:, :, :gains.shape[2]]
    nvar = 2 * cell_on.sum((1, 2)) + spec.grid.m
    return (p * gains.float() / tt.shape[-1]).sum((1, 2)) / nvar


@torch.no_grad()
def sample(net, spec: GridSpec, cell_on, tt, budget, mode: str, prev_rule: bool, steps: int = 100,
           temperature: float = 1.0, greedy: Optional[torch.Tensor] = None,
           generator: Optional[torch.Generator] = None, x0: Optional[torch.Tensor] = None,
           trace: Optional[dict] = None, roll_feedback: int = 0, frozen: Optional[torch.Tensor] = None,
           start_step: int = 0, first_guess: Optional[torch.Tensor] = None, observer=None,
           noise: Optional[dict] = None, schedule: Optional[dict] = None):
    """Euler keep/resample: at step k each variable is replaced with probability
    1/(steps-k) by a draw from the model's prediction (the last step replaces all).
    ``net=None`` returns the uniform source itself (the random-source control).

    Partial sampling, for starting from a given state: ``x0`` is the state, ``start_step`` the step
    that matches how much of it is noise, ``first_guess`` what the first step's feedback sees (default:
    no feedback), and ``frozen`` (B, V) marks wires that keep their ``x0`` value in the sample and in
    every guess. ``observer(k, x, logits, guess, previous_guess)`` is called after each step and must
    not change them. All default to the plain sampler, drawing the same random numbers.

    ``schedule`` (``schedule.parse`` of the model's meta, E080) gives each wire its own replacement rate
    ``(kappa_l(t_{k+1}) - kappa_l(t_k)) / (1 - kappa_l(t_k))``; None is the linear path, unchanged.

    The step's *guess* is the top choice of every wire; it is always a legal circuit. A
    network with feedback sees the previous step's guess, so feedback costs no extra network
    call; ``roll_feedback=r`` hands each example the guess of the example r places away (the
    counterfactual test of whether feedback is used). ``trace`` (a dict) is filled with
    ``first_match`` (first step whose guess computes ``tt``, -1 if none), ``match_steps``,
    ``match_wires`` and ``wrong_curve`` (wrong bits of the guess per step). Tracing draws no
    random numbers, so the returned samples are the same with and without it."""
    allowed = allowed_mask(spec, cell_on, mode, prev_rule)
    x = uniform_sample(allowed, generator) if x0 is None else x0
    noise = noise or {}
    if x0 is None and noise.get("prior") == "empty":
        x = empty_outputs(spec, x, tt)
    if net is None:
        return x
    block = noise.get("sampler") == "block"
    redamage = noise.get("sampler") == "recorrupt"
    B = x.shape[0]
    feedback = net.cfg.feedback != "none"
    guess = first_guess
    if trace is not None:
        first = torch.full((B,), -1, dtype=torch.long, device=x.device)
        count = torch.zeros(B, dtype=torch.long, device=x.device)
        match = x.clone()
        curve = torch.zeros(B, steps, dtype=torch.long, device=x.device)
    for k in range(start_step, steps):
        t = torch.full((B,), k / steps, device=x.device)
        fb = None
        if feedback and guess is not None:
            fb = guess.roll(roll_feedback, 0) if roll_feedback else guess
        with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=x.device.type == "cuda"):
            logits = net(spec, x, cell_on, tt, t, budget, guess=fb)
        lg = masked_logits(logits, allowed)
        u = torch.rand(lg.shape, device=x.device, generator=generator).clamp_(1e-10, 1.0)
        draw = (lg / max(temperature, 1e-6) - torch.log(-torch.log(u))).argmax(-1)
        if greedy is not None and greedy.any():
            draw = torch.where(greedy[:, None], lg.argmax(-1), draw)
        if redamage:                                    # predict, then re-damage to the next noise level
            if k == steps - 1:
                rep = torch.ones_like(x, dtype=torch.bool)
            else:
                draw = redamage_step(spec, noise, draw, allowed, cell_on, tt, (k + 1) / steps, generator)
                rep = torch.ones_like(x, dtype=torch.bool)
        elif block:                                     # commit whole connected blocks of changes
            rep = block_commit(spec, x, draw, 1.0 / (steps - k), generator)
        elif schedule is not None:                      # E080: per-layer rates of the layer-staggered path
            p = replace_prob(spec, schedule, k / steps, (k + 1) / steps, B, x.device)
            rep = torch.rand(x.shape, device=x.device, generator=generator) < p
        else:
            rep = torch.rand(x.shape, device=x.device, generator=generator) < 1.0 / (steps - k)
        if frozen is not None:
            rep = rep & ~frozen
        x = torch.where(rep, draw, x)
        previous, guess = guess, lg.argmax(-1)
        if frozen is not None:
            guess = torch.where(frozen, x, guess)
        if observer is not None:
            observer(k, x, lg, guess, previous)
        if trace is not None:
            with uncounted():                          # analysis only: not part of the sampler's work
                _, outs, _ = simulate(spec, guess, cell_on)
            wrong = (outs ^ tt).sum((1, 2))
            curve[:, k] = wrong
            hit = wrong == 0
            new = hit & (first < 0)
            match[new] = guess[new]
            first[new] = k
            count += hit.long()
    if trace is not None:
        trace.update(first_match=first, match_steps=count, match_wires=match, wrong_curve=curve)
    return x


def empty_outputs(spec: GridSpec, x, tt):
    """``x`` with every output pointer at its best constant or input literal: the empty circuit (the start of
    the edit-shaped noise's ``empty`` prior; same order of ties as ``EditNoise.best_literal``)."""
    g = spec.grid
    LW = spec.LW
    R = tt.shape[-1]
    pis = spec.pi_cols.to(tt.device)                                        # (n, R)
    cols = [torch.zeros(R, dtype=torch.bool, device=tt.device), torch.ones(R, dtype=torch.bool, device=tt.device)]
    lits = [0, 1]
    for i in range(g.n):
        for p in (0, 1):
            cols.append(pis[i] ^ bool(p))
            lits.append(2 * (1 + i) + p)
    C = torch.stack(cols)                                                   # (K, R)
    wrong = (C[None, None] != tt[:, :, None]).sum(-1)                       # (B, m, K)
    best = torch.tensor(lits, device=x.device)[wrong.argmin(-1)]
    x = x.clone()
    x[:, 2 * LW:] = best
    return x


def block_commit(spec: GridSpec, x, draw, p: float, generator=None):
    """(B, V) bool: which variables take their draw this step. Changed cells (a slot whose draw differs) that
    read one another in the drawn state form one block, an output joins the block of the cell it points to,
    and each block is committed whole with probability ``p``. With one-wire blocks this is the per-wire
    keep/resample sampler."""
    g = spec.grid
    LW, n = spec.LW, g.n
    diff = (draw != x)
    u = torch.rand(x.shape, device=x.device, generator=generator)
    if p >= 1.0:
        return diff | True
    d = diff.cpu().numpy()
    dr = draw.cpu().numpy()
    un = u.cpu().numpy()
    rep = np.zeros_like(d)
    for b in range(d.shape[0]):
        cell_ch = d[b, 0:2 * LW:2] | d[b, 1:2 * LW:2]
        out_ch = d[b, 2 * LW:]
        ids = np.flatnonzero(cell_ch)
        if not len(ids) and not out_ch.any():
            continue
        parent = {int(c): int(c) for c in ids}

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a
        for c in ids:
            for v in (2 * c, 2 * c + 1):
                nd = int(dr[b, v]) >> 1
                e = nd - 1 - n
                if 0 <= e < LW and cell_ch[e]:
                    ra, rb = find(int(c)), find(e)
                    if ra != rb:
                        parent[ra] = rb
        roots = {}
        for c in ids:
            r = find(int(c))
            roots.setdefault(r, un[b, 2 * c] < p)
            if roots[r]:
                rep[b, 2 * c] = d[b, 2 * c]
                rep[b, 2 * c + 1] = d[b, 2 * c + 1]
        for j in np.flatnonzero(out_ch):
            v = 2 * LW + j
            e = (int(dr[b, v]) >> 1) - 1 - n
            if 0 <= e < LW and cell_ch[e]:
                rep[b, v] = roots[find(e)]
            else:
                rep[b, v] = un[b, v] < p
    return torch.from_numpy(rep).to(x.device)


def redamage_step(spec: GridSpec, noise: dict, draw, allowed, cell_on, tt, t_next: float, generator=None):
    """The re-damage sampler's step: the drawn clean circuit corrupted by the model's own training noise at
    level ``t_next`` (per-wire noise for per-wire models, edit-shaped noise for edit models)."""
    if noise.get("kind", "wire") != "edits":
        tt_ = torch.full((draw.shape[0],), t_next, device=draw.device)
        keep = torch.rand(draw.shape, device=draw.device, generator=generator) < tt_[:, None]
        return torch.where(keep, draw, uniform_sample(allowed, generator))
    from .edit_noise import redamage_batch
    seed = int(torch.randint(0, 2 ** 31 - 1, (1,), device=draw.device, generator=generator).item())
    xs = redamage_batch(spec.grid, noise, draw.cpu().numpy(), cell_on.cpu().numpy(), tt.cpu().numpy(), t_next, seed)
    return torch.from_numpy(xs).to(draw.device)
