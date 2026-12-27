"""Per-wire noise schedules for the grid flow (E080).

The default (``linear``) is today's mixture path: every wire keeps its reference value with probability
``kappa(t) = t``. ``layer_power`` gives a wire of a gate in layer ``l`` (1 = bottom, L = top; output pointers
count as layer L) the scheduler ``kappa_l(t) = t ** gamma_l`` with

    gamma_l = gamma_bottom * (gamma_top / gamma_bottom) ** ((l - 1) / (L - 1)).

Every ``kappa_l`` is 0 at t = 0 and 1 only at t = 1, so every layer is still resampled to the end. A coordinate-wise
scheduler keeps the factorized conditional path, so the posterior target (the reference wire) is unchanged; only the
corruption and the sampler's replacement rate change. The sampler replaces a wire at step k with probability
``(kappa(t_{k+1}) - kappa(t_k)) / (1 - kappa(t_k))``, which for ``gamma = 1`` on the uniform grid is today's
``1 / (steps - k)``; the last step replaces every wire.

``None`` everywhere means ``linear``, and the linear paths in ``flow`` are left untouched so default training and
sampling draw exactly the same random numbers as before.
"""
from __future__ import annotations

from typing import List, Optional

import numpy as np
import torch

from .grid import GridSpec, uniform_sample

LINEAR, LAYER_POWER = "linear", "layer_power"


def parse(sched) -> Optional[dict]:
    """A config's ``schedule`` (None, "linear", or a dict with ``kind``) -> None for linear, else a clean dict."""
    if sched is None or sched == LINEAR:
        return None
    if isinstance(sched, str):
        raise ValueError(f"unknown schedule: {sched}")
    kind = sched.get("kind", LINEAR)
    if kind == LINEAR:
        return None
    if kind != LAYER_POWER:
        raise ValueError(f"unknown schedule kind: {kind}")
    gb, gt = float(sched["gamma_bottom"]), float(sched["gamma_top"])
    if gb <= 0 or gt <= 0:
        raise ValueError("schedule exponents must be positive")
    return {"kind": LAYER_POWER, "gamma_bottom": gb, "gamma_top": gt}


def var_gamma(spec: GridSpec, sched: dict) -> torch.Tensor:
    """(V,) exponent of every variable: its gate's layer (outputs: the top layer L)."""
    L = spec.grid.L
    lay = spec.var_layer.clamp(max=L).float()                 # outputs have var_layer L + 1
    frac = (lay - 1) / max(L - 1, 1)
    gb, gt = sched["gamma_bottom"], sched["gamma_top"]
    return gb * (gt / gb) ** frac


def kappa(spec: GridSpec, sched: dict, t: torch.Tensor) -> torch.Tensor:
    """(B, V) keep probability of every variable at times ``t`` (B,)."""
    g = var_gamma(spec, sched).to(t.device)
    return t.float().clamp(0, 1)[:, None] ** g[None, :]


def corrupt(spec: GridSpec, sched: Optional[dict], x1, allowed, t, generator: Optional[torch.Generator] = None):
    """As ``flow.corrupt`` with the per-wire keep probability ``kappa_l(t)``; the same random draws."""
    if sched is None:
        keep_p = t[:, None]
    else:
        keep_p = kappa(spec, sched, t)
    keep = torch.rand(x1.shape, device=x1.device, generator=generator) < keep_p
    return torch.where(keep, x1, uniform_sample(allowed, generator))


def replace_prob(spec: GridSpec, sched: Optional[dict], t_now: float, t_next: float, B: int, device) -> torch.Tensor:
    """(B, V) or scalar: the probability that a wire is redrawn on the step from ``t_now`` to ``t_next``."""
    if t_next >= 1.0:
        return torch.ones(1, device=device)
    if sched is None:
        return torch.full((1,), (t_next - t_now) / (1.0 - t_now), device=device)
    a = kappa(spec, sched, torch.full((1,), t_now, device=device))
    b = kappa(spec, sched, torch.full((1,), t_next, device=device))
    return ((b - a) / (1 - a).clamp(min=1e-12)).clamp(0, 1)


def time_grid(kind: str, N: int) -> Optional[List[float]]:
    """The sampler's time grid (E083): ``uniform`` -> None (the sampler's own k / N, bit-identical to the default);
    ``late_quadratic`` -> t_k = 1 - (1 - k/N)^2 (small steps late, where wires settle)."""
    k = np.arange(N + 1) / N
    if kind == "uniform":
        return None
    if kind == "late_quadratic":
        return (1 - (1 - k) ** 2).tolist()
    raise ValueError(f"unknown time grid: {kind}")
