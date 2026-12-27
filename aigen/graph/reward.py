"""Functional credit in fixed or sampled complete contexts.

The joint surrogate's expected *gradient*, not its value, equals the gradient of
expected complete-circuit bit accuracy divided by the number of active wires.
Discrete contexts and all counterfactual gains are detached.
"""
from __future__ import annotations

import torch

from .flow import fix_reward, masked_logits
from .grid import rewire_gains


def draw_context(logits, allowed, generator):
    if generator is None:
        raise ValueError("joint reward needs an independent RNG")
    with torch.no_grad():
        p = masked_logits(logits.detach(), allowed).softmax(-1)
        return torch.multinomial(p.flatten(0, 1), 1, generator=generator).reshape(p.shape[:2])


def context_reward(spec, logits, allowed, context, cell_on, tt):
    """One conditional gradient estimate, with exact alternatives for every wire."""
    with torch.no_grad():
        gains, wrong = rewire_gains(spec, context, cell_on, tt)
    p = masked_logits(logits, allowed).softmax(-1)[..., :gains.shape[-1]]
    nvar = 2 * cell_on.sum((1, 2)) + spec.grid.m
    rows = tt.shape[-1] * tt.shape[-2]
    surrogate = (p * (gains.float() / rows)).sum((1, 2)) / nvar
    return surrogate, 1 - wrong.float() / rows


def reward_terms(spec, logits, allowed, guess, cell_on, tt, samples, generator):
    """All arms evaluate identical local/joint work; only the selected term trains."""
    if samples < 1:
        raise ValueError("joint reward samples must be positive")
    local = fix_reward(spec, logits, allowed, guess, cell_on, tt)
    joint, accuracy = [], []
    for _ in range(samples):
        z = draw_context(logits, allowed, generator)
        value, acc = context_reward(spec, logits, allowed, z, cell_on, tt)
        joint.append(value)
        accuracy.append(acc)
    return local.mean(), torch.stack(joint).mean(), {
        "local_reward": local.detach().mean().item(),
        "joint_surrogate": torch.stack(joint).detach().mean().item(),
        "joint_sample_accuracy": torch.stack(accuracy).mean().item(),
    }


def gradient_stats(ce, local, joint, parameters, weight=20.0):
    """Parameter-gradient diagnostics, before clipping; retain graph for training."""
    params = tuple(p for p in parameters if p.requires_grad)
    def grad(value):
        return torch.autograd.grad(value, params, retain_graph=True, allow_unused=True)
    def dot(a, b):
        return sum((x.float() * y.float()).sum() for x, y in zip(a, b) if x is not None and y is not None)
    cg = grad(ce)
    cn = dot(cg, cg).sqrt()
    result = {"ce_grad_norm": float(cn)}
    for name, value in (("local", local), ("joint", joint)):
        rg = grad(-weight * value)
        rn = dot(rg, rg).sqrt()
        result[f"{name}_grad_norm"] = float(rn)
        result[f"{name}_ce_grad_cosine"] = float(dot(cg, rg) / (cn * rn)) if cn > 0 and rn > 0 else float("nan")
    return result
