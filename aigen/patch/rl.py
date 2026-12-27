"""Group-relative policy gradient on the patch decoder with exact rewards (E089; fixing program §3).

At a training state and root the decoder samples a group of G patches. Each is installed on a copy of the grid state
and simulated exactly. Reward of patch i (README §2):

* ``step``: ``rows_fixed * (wrong rows before - after) + net_live_gates * (live gates after - before)``, i.e. rows
  fixed minus half a row per net new live gate (an edit that frees gates is rewarded);
* ``episode``: the same quantity measured ``horizon`` rounds later, the following rounds played by a verified loop
  with the given proposer (M roots x K patches), with the net live gates of all those rounds;
* a malformed or uninstallable patch gets ``malformed``; every reward is floored at ``floor``.

Advantage ``A_i = (r_i - mean) / (std + eps)`` over the group, zero when the rewards are all equal. Loss:
``-mean_i A_i log pi(patch_i | state, root)`` (the log-probability of the sampled action sequence) plus ``beta`` times
the parent's set imitation loss on a teacher-labelled batch (the anchor).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from ..graph import debug_loop as DL
from ..layered import Grid

NEG = -1e9


def commit_reward(gain: int, new_gates: int, weights: Dict[str, float]) -> float:
    """The ``form: commit`` reward: what the verified loop that deploys the policy values.

    The loop commits an edit only if it lowers the wrong rows, and among those it picks the most rows fixed per new
    gate (``loop_variants.run_proposals``). So an improving edit earns exactly that key, ``gain / (1 + new gates)``,
    and gates it frees earn nothing on their own (the loop would never commit an edit for them). A non-improving edit
    earns ``harm_per_row * gain - non_improving`` (gain <= 0): always below every improving edit, still ordered by the
    harm it does (for the unverified column), and never floored, so destroying many rows is not priced like a
    near-miss. Rows dominate gates by construction; the linear form's -0.5 row per net live gate made 1-row fixes worth
    0 or less and paid +0.5 row for every gate an edit disconnected (README addendum 2026-11-19)."""
    if gain > 0:
        return float(gain) / (1.0 + max(int(new_gates), 0))
    return weights.get("harm_per_row", 0.1) * float(gain) - weights.get("non_improving", 0.1)


def step_reward(circ, plan, weights: Dict[str, float], malformed: float = -2.0, floor: float = -2.0) -> float:
    """Reward of installing ``plan`` (a loop Plan, or None when the patch was malformed) on a copy of ``circ``.
    ``weights["form"]``: ``linear`` (default, E089 as run) or ``commit`` (``commit_reward``; ``floor`` is ignored)."""
    if plan is None:
        return float(malformed)
    c = circ.clone()
    if not DL.apply_plan(c, plan):
        return float(malformed)
    if weights.get("form", "linear") == "commit":
        return commit_reward(circ.wrong - c.wrong, plan.new_gates, weights)
    r = weights.get("rows_fixed", 1.0) * (circ.wrong - c.wrong) + \
        weights.get("net_live_gates", -0.5) * (int(c.live.sum()) - int(circ.live.sum()))
    return float(max(r, floor))


def episode_reward(circ, plan, weights: Dict[str, float], horizon: int, proposer, localize: str, scorer, M: int, K: int,
                   budget: int, rng, malformed: float = -2.0, floor: float = -2.0) -> float:
    """The step quantity measured ``horizon`` rounds after installing ``plan``, the later rounds by the verified loop."""
    if plan is None:
        return float(malformed)
    c = circ.clone()
    if not DL.apply_plan(c, plan):
        return float(malformed)
    commit = weights.get("form", "linear") == "commit"
    if commit and circ.wrong - c.wrong <= 0:
        # the verified loop would reject this first edit, so the rounds after it never happen: no credit for them
        # (the linear form credits "disconnect a cone, then let later rounds rebuild in the freed cells")
        return commit_reward(circ.wrong - c.wrong, plan.new_gates, weights)
    res = None
    if horizon > 1 and c.wrong:
        res = DL.run_loop(c, localize, "learned", horizon - 1, budget, rng, proposer=proposer, scorer=scorer,
                          proposals={"M": M, "K": K}, min_size=False)
    if commit:
        return commit_reward(circ.wrong - c.wrong, plan.new_gates + (res.new_gates if res is not None else 0), weights)
    r = weights.get("rows_fixed", 1.0) * (circ.wrong - c.wrong) + \
        weights.get("net_live_gates", -0.5) * (int(c.live.sum()) - int(circ.live.sum()))
    return float(max(r, floor))


def advantages(rewards: np.ndarray, eps: float = 1e-6, improving: Optional[np.ndarray] = None) -> np.ndarray:
    """(B, G) rewards -> group-relative advantages (zero for a group whose rewards are all equal).

    ``improving`` ((B, G) bool), if given, zeroes every group in which no sample lowers the wrong rows. At such a root
    the only thing the normalized advantage can teach is how to fail more cheaply; under the linear reward that is
    "disconnect gates" (each freed gate pays half a row), which is how E089's arms learned to shrink circuits. Most of
    E089's pool roots are of this kind (the heuristic's top roots usually have no improving patch within 3 gates)."""
    r = np.asarray(rewards, np.float64)
    mu = r.mean(1, keepdims=True)
    sd = r.std(1, keepdims=True)
    a = (r - mu) / (sd + eps)
    a[np.broadcast_to(sd < 1e-12, a.shape)] = 0.0
    if improving is not None:
        a[~np.asarray(improving, bool).any(1)] = 0.0
    return a


def seq_logprob(net, b, acts: torch.Tensor, ex: torch.Tensor) -> torch.Tensor:
    """Log-probability of each action sequence (S, S_len) of example ``ex`` (S,), with gradient."""
    H = net.encode(b)
    lp = torch.zeros(len(ex), device=H.device)
    for t in range(acts.shape[1]):
        on = acts[:, t] >= 0
        if not on.any():
            break
        idx = torch.nonzero(on).squeeze(1)
        prefix = torch.where(acts[idx] >= 0, acts[idx], torch.zeros_like(acts[idx]))
        lg = torch.log_softmax(net.step_logits(H, b, ex[idx], prefix, t), -1)
        lp = lp.index_add(0, idx, lg.gather(1, acts[idx, t:t + 1]).squeeze(1))
    return lp


def seq_entropy_proxy(lp: torch.Tensor) -> float:
    """Mean negative log-probability of the sampled sequences (a Monte Carlo estimate of the policy's entropy)."""
    return float(-lp.detach().mean())


def reward_job(job):
    """Worker: rewards of a group of decoded patches at one (state, root). job = ((n, L, W), x, tt, cell, patches,
    reward kind, reward config)."""
    from .propose import grid_hole, patch_plan, state_view, well_formed
    (n, L, W), x, tt, cell, patches, kind, rc = job
    torch.set_num_threads(1)
    c = DL.Circuit(Grid(n, 1, L, W), np.asarray(x, np.int64), int(tt))
    view = state_view(c)
    h = grid_hole(c, cell, view)
    t = _target(c, cell)
    w = rc.get("step", {"rows_fixed": 1.0, "net_live_gates": -0.5})
    out = []
    for p in patches:
        plan = None
        if p is not None and well_formed(h, p):
            plan = patch_plan(c, t, p, view[1])
        if kind == "step":
            out.append(step_reward(c, plan, w, rc.get("malformed", -2.0), rc.get("floor", -2.0)))
        else:
            ep = rc["episode"]
            from .propose import NetProposer
            prop = NetProposer(rc["policy_ckpt"], budget=int(rc.get("gate_budget", 3)), option=rc.get("option", "plain"))
            scorer = None
            if rc.get("localize") == "ranker":
                from ..graph.root_features import RankerScorer
                scorer = RankerScorer(rc["ranker"])
            cont = ep.get("continue_with", {})
            out.append(episode_reward(c, plan, w, int(ep["horizon_rounds"]), prop, rc.get("localize", "heuristic"), scorer,
                                      int(cont.get("M", 3)), int(cont.get("K", 8)), 80, np.random.default_rng(0),
                                      rc.get("malformed", -2.0), rc.get("floor", -2.0)))
    return out


def _target(c, cell):
    for t in c.targets():
        if (t.kind == "cell" and t.cell == cell) or (cell < 0 and t.kind == "output"):
            return t
    raise KeyError(cell)


def pool_job(job):
    """Worker: one training state for the pool: the policy's verified loop from a start for ``rounds`` rounds, then
    one of the top-M roots of the root choice. job = ((n, L, W), x, tt, rounds, policy ckpt, option, budget, localize,
    ranker, M, K, seed[, fallthrough, improvable_only, improvable_by]) -> (x, cell) or None if the state is exact.
    ``improvable_by`` (2026-11-19; dict, default {} = the greedy cap-3 solver as before): the ``Solver`` options that
    judge "this root has an improving patch", e.g. ``{"builder": "enumerate", "signals": 24, "cap": 3}``."""
    from .propose import NetProposer
    (n, L, W), x, tt, rounds, ckpt, option, budget, localize, ranker, M, K, seed = job[:12]
    fall = int(job[12]) if len(job) > 12 else 0          # optional: proposal-loop root fall-through
    improvable_only = bool(job[13]) if len(job) > 13 else False
    judge = dict(job[14]) if len(job) > 14 and job[14] else {}
    torch.set_num_threads(1)
    c = DL.Circuit(Grid(n, 1, L, W), np.asarray(x, np.int64), int(tt))
    rng = np.random.default_rng(seed)
    scorer = None
    if localize == "ranker":
        from ..graph.root_features import RankerScorer
        scorer = RankerScorer(ranker)
    if rounds and c.wrong:
        prop = NetProposer(ckpt, budget=budget, option=option, seed=seed)
        DL.run_loop(c, localize, "learned", rounds, 80, rng, proposer=prop, scorer=scorer,
                    proposals={"M": M, "K": K, "fallthrough": fall}, min_size=False)
    if c.wrong == 0:
        return None
    from ..graph.loop_variants import order_roots
    targets = [t for t in c.targets() if t.gain > 0]
    order, _ = order_roots(c, targets, localize, rng, scorer)
    if improvable_only:
        # keep roots where the exact solver (cap 3) finds a patch that lowers the wrong rows: groups at other roots
        # carry no "fix" signal, only "fail cheaply" (see ``advantages``). The greedy solver finds one at about a fifth
        # of the roots where an exhaustive 3-gate search does (architecture revision 2026-11-19), hence ``judge``.
        # Only the first M improvable roots are needed (one is drawn among them), so the scan stops there.
        cap = int(judge.pop("cap", 3))
        solver = DL.Solver(c, 80, 1, cap=cap, **judge)

        def improves(t):
            p = solver.best_plan(t)
            if p is None:
                return False
            c2 = c.clone()
            return DL.apply_plan(c2, p) and c2.wrong < c.wrong
        kept = []
        for t in order:
            if len(kept) >= M:
                break
            if improves(t):
                kept.append(t)
        order = kept
    if not order:
        return None
    t = order[int(rng.integers(min(M, len(order))))]
    return c.x.copy(), (t.cell if t.kind == "cell" else -1)
