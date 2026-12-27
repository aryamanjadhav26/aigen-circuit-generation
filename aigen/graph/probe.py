"""Helpers for diagnostics of trained whole-graph generators (no training code depends on them).

* ``output_cone``: which cells the output actually reads, structurally (not by gain).
* ``live_vars``: the wires of those cells plus the output pointers.
* ``sample_scheduled``: the sampler of ``flow.sample`` (every-cell grid) with a per-step temperature and
  an observer. With the default schedule it draws exactly the same random numbers and returns exactly
  the same samples as ``flow.sample`` (tested in ``tests/test_probe.py``).
"""
from __future__ import annotations

from typing import Callable, Optional, Sequence

import torch

from .flow import masked_logits
from .grid import FULL, GridSpec, allowed_mask, output_cone, uniform_sample  # noqa: F401 (output_cone re-exported)


def live_vars(spec: GridSpec, x: torch.Tensor) -> torch.Tensor:
    """(B, V) bool: both slots of every cone cell, and every output pointer."""
    cone = output_cone(spec, x)
    m = spec.grid.m
    return torch.cat([cone.repeat_interleave(2, 1),
                      torch.ones(x.shape[0], m, dtype=torch.bool, device=x.device)], 1)


@torch.no_grad()
def sample_scheduled(net, spec: GridSpec, cell_on, tt, budget, steps: int = 100,
                     generator: Optional[torch.Generator] = None, x0: Optional[torch.Tensor] = None,
                     start_step: int = 0, first_guess: Optional[torch.Tensor] = None,
                     temperature_at: Optional[Callable[[int], float]] = None, greedy: bool = False,
                     frozen: Optional[torch.Tensor] = None, observer=None,
                     greedy_at: Optional[Callable[[int], bool]] = None,
                     times: Optional[Sequence[float]] = None, commit: str = "random",
                     schedule: Optional[dict] = None):
    """Euler keep/resample on the every-cell grid, as ``flow.sample``: at step k each wire is replaced with
    probability 1/(steps-k) by a draw from the prediction (the last step replaces all). ``temperature_at(k)``
    gives the step's temperature (default 1). ``greedy`` draws the top choice at every step. The random
    numbers drawn do not depend on either, so two schedules from the same generator state share their prefix
    up to the first step where they differ. ``greedy_at(k)`` makes only the steps it names greedy (E065's
    greedy last step). ``observer(k, x, logits, guess, previous_guess)`` sees each step.

    E083 options, all defaulting to the plain sampler with the same random numbers:

    * ``times`` (steps + 1 values, 0 to 1): the time grid. Step k shows the network ``times[k]`` and replaces each
      wire with probability ``(times[k+1] - times[k]) / (1 - times[k])``; the uniform grid ``k / steps`` gives
      ``1 / (steps - k)``.
    * ``commit="confidence"`` (a labelled heuristic): each step replaces the same *number* of wires as the random
      rule would in expectation (a running fractional count, so the totals match), choosing the wires with the
      highest top-choice probability among those not yet committed in the current pass (a pass ends when every
      wire has been committed once). The values are the same draws; the random rule's numbers are still drawn so
      the draws stay aligned with ``random``. The last step replaces every wire, as always.
    * ``schedule`` (``schedule.parse``): per-layer replacement rates of the layer-staggered path (E080 models)."""
    from .schedule import replace_prob
    if commit not in ("random", "confidence"):
        raise ValueError(f"unknown commit order: {commit}")
    if times is not None:
        times = [float(v) for v in times]
        if len(times) != steps + 1 or abs(times[0]) > 1e-12 or abs(times[-1] - 1.0) > 1e-12:
            raise ValueError("times must hold steps + 1 values from 0 to 1")
    if commit == "confidence" and schedule is not None:
        raise ValueError("confidence-ordered commitment is defined for the linear path only")
    allowed = allowed_mask(spec, cell_on, FULL, False)
    x = uniform_sample(allowed, generator) if x0 is None else x0
    B, V = x.shape
    feedback = net.cfg.feedback != "none"
    guess = first_guess
    acc = 0.0
    committed = torch.zeros(B, V, dtype=torch.bool, device=x.device)
    for k in range(start_step, steps):
        tk = k / steps if times is None else times[k]
        t = torch.full((B,), tk, device=x.device)
        fb = guess if (feedback and guess is not None) else None
        with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=x.device.type == "cuda"):
            logits = net(spec, x, cell_on, tt, t, budget, guess=fb)
        lg = masked_logits(logits, allowed)
        u = torch.rand(lg.shape, device=x.device, generator=generator).clamp_(1e-10, 1.0)
        temp = 1.0 if temperature_at is None else float(temperature_at(k))
        draw = (lg / max(temp, 1e-6) - torch.log(-torch.log(u))).argmax(-1)
        if greedy or (greedy_at is not None and greedy_at(k)):
            draw = lg.argmax(-1)
        r = torch.rand(x.shape, device=x.device, generator=generator)
        if times is None and schedule is None:
            p = 1.0 / (steps - k)
            rep = r < p
        else:
            t_next = (k + 1) / steps if times is None else times[k + 1]
            pv = replace_prob(spec, schedule, tk, t_next, B, x.device)
            rep = r < pv
            p = float(pv.mean()) if schedule is None else None
        if commit == "confidence":
            if k == steps - 1:
                rep = torch.ones_like(rep)
            else:
                acc += p * V
                nk = int(acc)
                acc -= nk
                rep = torch.zeros_like(rep)
                if nk > 0:
                    conf = torch.softmax(lg, -1).amax(-1).masked_fill(committed, -1.0)
                    idx = conf.topk(min(nk, V), dim=1).indices
                    rep.scatter_(1, idx, True)
                    committed |= rep
                    committed[committed.all(1)] = False
        if frozen is not None:
            rep = rep & ~frozen
        x = torch.where(rep, draw, x)
        previous, guess = guess, lg.argmax(-1)
        if frozen is not None:
            guess = torch.where(frozen, x, guess)
        if observer is not None:
            observer(k, x, lg, guess, previous)
    return x
