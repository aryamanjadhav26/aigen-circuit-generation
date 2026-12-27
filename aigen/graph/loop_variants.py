"""Loop options of the fixing program (docs/whole_aig_flow_handoff/fixing_program_2026-11-13.md §5.1 items 7 and 9).

Every function here is reached from ``debug_loop.run_loop`` through an option that is off by default, so the loop of
E054-E072 is unchanged when none is given.

* ``run_proposals``: per round, the top M roots by the localizer and K proposals per root (a learned or teacher
  ``proposer``, or the oracle patch). Every proposal is installed on a copy and simulated exactly (each simulation
  counts in ``debug_loop.SIMS``); the one with the most rows fixed per new gate (ties: more rows, then fewer gates)
  is committed if it lowers the wrong rows (*verified*). ``commit="raw"`` installs the top root's first proposal with
  no check (the unverified column: what the network's edits do on their own).
* ``run_beam``: a beam over edit sequences (E090 ``beam4``); with one state and one expansion it is the parent loop.
* ``sideways_move``: at a stall, the edit of at most one gate per root (a re-wire of the root gate, or an existing
  signal) that worsens the wrong rows least, by at most ``max_worse``, and changes a live gate's function (E090).
* ``pair_move``: at a stall, two roots re-wired together, scored exactly with ``requirement.joint_pass`` (E090).
* ``cleanup_pass``: after an edit, gates replaced by an existing signal or by one gate over existing signals at no
  higher local cost when live gates fall (E090).

Tables are one uint64 word: at most 6 inputs for the variants (the proposal loop itself has no limit).
"""
from __future__ import annotations

from itertools import combinations
from typing import Dict, List, Optional

import numpy as np

from .debug_loop import SIMS, Circuit, LoopResult, Plan, Solver, Target, apply_plan, int_of, live_aig, tree_cost
from .window_teacher import popcount64

U = np.uint64


def _bump(stats: Optional[dict], key: str, v: float = 1) -> None:
    if stats is not None:
        stats[key] = stats.get(key, 0) + v


# --------------------------------------------------------------------------------------- the proposal loop
def order_roots(circ: Circuit, targets: List[Target], localize: str, rng, scorer=None, solver=None):
    """Roots in the localizer's order. For ``oracle`` also returns each root's oracle plan."""
    plans = {}
    if localize == "output":
        order = [t for t in targets if t.kind == "output"]
    elif localize == "heuristic":
        cells = sorted((t for t in targets if t.kind == "cell"), key=lambda t: (-t.gain, t.layer, t.cell))
        order = cells + [t for t in targets if t.kind == "output"]
    elif localize == "ranker":
        sc = np.asarray(scorer(circ, targets), dtype=np.float64)
        order = [targets[i] for i in sorted(range(len(targets)), key=lambda i: (-sc[i], i))]
    elif localize == "random":
        order = [targets[i] for i in rng.permutation(len(targets))]
    elif localize == "oracle":
        scored = []
        for t in targets:
            p = solver.best_plan(t)
            if p is not None:
                scored.append((p.gain / (1 + p.new_gates), p.gain, -p.new_gates, -len(scored), t, p))
        scored.sort(key=lambda s: s[:4], reverse=True)
        order = [s[4] for s in scored]
        plans = {id(s[4]): s[5] for s in scored}
    else:
        raise ValueError(f"localization {localize} has no proposal-loop form")
    return order, plans


def run_proposals(circ: Circuit, localize: str, patch: str, max_steps: int, budget: int, rng, cap=None,
                  rounds: Optional[list] = None, proposer=None, scorer=None, proposals: Optional[dict] = None,
                  commit: str = "verified", stats: Optional[dict] = None, sideways: Optional[dict] = None,
                  pair: Optional[dict] = None, cleanup: Optional[dict] = None,
                  solver: Optional[dict] = None) -> LoopResult:
    """The proposal loop (module doc). ``sideways`` / ``pair`` act at a stall and ``cleanup`` after each committed
    edit, as in ``run_loop``; the best state seen is kept when ``sideways`` is on. ``solver`` (``Solver`` options, e.g.
    ``{"builder": "enumerate"}``) sets the oracle patch's builder; None is the greedy solver."""
    proposals = proposals or {}
    sopts = dict(solver or {})
    best_seen = (circ.wrong, int(circ.live.sum()), circ.x.copy()) if sideways else None
    moves = 0
    M, K = int(proposals.get("M", 1)), int(proposals.get("K", 1))
    if commit == "raw":
        M = K = 1
    elif commit != "verified":
        raise ValueError(f"unknown commit {commit}")
    # ``fallthrough`` (verified commit only): when no proposal at the top M roots lowers the wrong rows, try the next
    # M roots of the same order, up to ``fallthrough`` further windows (-1: every root), before declaring a stall.
    # Off (0) reproduces the loop of E075/E089 exactly, which stops at the first failed window: with a deterministic
    # localizer the state does not change, so the same M roots come back and the loop can never move again.
    fall = int(proposals.get("fallthrough", 0))
    curve, steps, attempts, new_gates = [circ.wrong], 0, 0, 0
    stuck = False
    while circ.wrong and steps < max_steps:
        sims0 = SIMS[0]
        targets = [t for t in circ.targets() if t.gain > 0]
        solver = Solver(circ, budget, 1, cap=cap, **sopts) if "oracle" in (localize, patch) else None
        order, oplans = order_roots(circ, targets, localize, rng, scorer, solver)
        windows = 1 if commit == "raw" or fall == 0 else (-(-len(order) // M) if fall < 0 else 1 + fall)
        for wi in range(max(1, windows)):
            roots = order[wi * M:(wi + 1) * M]
            if wi > 0 and not roots:
                break
            if not roots:
                props = []
            elif patch == "oracle":
                props = [[oplans[id(t)] if id(t) in oplans else solver.best_plan(t)] for t in roots]
            else:
                props = proposer(circ, roots, K)
            flat = [p for ps in props for p in ps if p is not None]
            attempts += len(flat)
            _bump(stats, "proposals", len(flat))
            why = ""
            chosen = None
            if commit != "raw":
                best, misplaced = None, 0
                for i, p in enumerate(flat):
                    c2 = circ.clone()
                    _bump(stats, "verified")
                    if not apply_plan(c2, p):
                        misplaced += 1
                        continue
                    gain = circ.wrong - c2.wrong
                    if gain > 0:
                        _bump(stats, "improving")
                        key = (gain / (1 + p.new_gates), gain, -p.new_gates, -i)
                        if best is None or key > best[0]:
                            best = (key, p, c2)
                if best is not None:
                    before = circ.wrong
                    circ.adopt(best[2])
                    chosen = (best[1], before - circ.wrong)
                    if wi > 0:
                        _bump(stats, "fallthrough_commits")
                        _bump(stats, "fallthrough_windows", wi)
                    break
                why = "placement" if flat and misplaced == len(flat) else "rejected"
        if commit == "raw":
            if not flat:
                why = "rejected"
            else:
                p = flat[0]
                before = circ.wrong
                if apply_plan(circ, p):
                    chosen = (p, before - circ.wrong)
                    _bump(stats, "raw_installed")
                    _bump(stats, "improving", int(before > circ.wrong))
                else:
                    why = "placement"
        if chosen is None and (sideways or pair) and commit == "verified":
            moved = None
            if sideways and moves < int(sideways.get("max_moves", 5)):
                moved = sideways_move(circ, int(sideways.get("max_rows_worse", 2)), stats)
            elif pair:
                moved = pair_move(circ, int(pair.get("top", 10)), int(pair.get("keep", 32)), stats)
            if moved is not None:
                moves += 1
                steps += 1
                curve.append(circ.wrong)
                if cleanup:
                    cleanup_pass(circ, stats)
                if rounds is not None:
                    rounds.append({"wrong": circ.wrong, "live": int(circ.live.sum()), "depth": circ.live_depth(),
                                   "size": -1, "new_gates": int(moved), "min_size": -1, "sims": SIMS[0] - sims0,
                                   "stall": "", "proposals": len(flat)})
                if best_seen is not None and (circ.wrong, int(circ.live.sum())) < best_seen[:2]:
                    best_seen = (circ.wrong, int(circ.live.sum()), circ.x.copy())
                continue
        if chosen is None:
            stuck = True
            if rounds is not None:
                rounds.append({"wrong": circ.wrong, "live": int(circ.live.sum()), "depth": circ.live_depth(),
                               "size": -1, "new_gates": 0, "min_size": -1, "sims": SIMS[0] - sims0, "stall": why,
                               "proposals": len(flat)})
            break
        p, gain = chosen
        new_gates += p.new_gates
        steps += 1
        if cleanup:
            cleanup_pass(circ, stats)
        if best_seen is not None and (circ.wrong, int(circ.live.sum())) < best_seen[:2]:
            best_seen = (circ.wrong, int(circ.live.sum()), circ.x.copy())
        curve.append(circ.wrong)
        if rounds is not None:
            rounds.append({"wrong": circ.wrong, "live": int(circ.live.sum()), "depth": circ.live_depth(),
                           "size": tree_cost(p.tree) if p.tree is not None else -1, "new_gates": p.new_gates,
                           "min_size": -1, "sims": SIMS[0] - sims0, "stall": "", "proposals": len(flat)})
    if best_seen is not None and (circ.wrong, int(circ.live.sum())) > best_seen[:2]:
        circ.x = best_seen[2]
        circ.refresh()
    if sideways or pair:
        _bump(stats, "moves", moves)
    return LoopResult(circ.wrong == 0, steps, attempts, curve, new_gates, 0, stuck)


# ------------------------------------------------------------------------------------------- the beam
def run_beam(circ: Circuit, max_steps: int, budget: int, cap=None, beam_states: int = 4, expand: int = 4,
             rounds: Optional[list] = None, stats: Optional[dict] = None) -> LoopResult:
    """Each round every beam state is expanded with its ``expand`` best installable oracle edits (by rows fixed per
    new gate); the ``beam_states`` distinct children with the fewest wrong rows (ties: fewer live gates) form the next
    beam. The best state ever seen is the result (installed into ``circ``)."""
    beam = [circ.clone()]
    best = circ.clone()
    curve, steps, stuck = [circ.wrong], 0, False
    while best.wrong and steps < max_steps:
        sims0 = SIMS[0]
        children: Dict[bytes, Circuit] = {}
        for st in beam:
            if st.wrong == 0:
                children.setdefault(st.x.tobytes(), st)
                continue
            solver = Solver(st, budget, 1, cap=cap)
            scored = []
            for t in [t for t in st.targets() if t.gain > 0]:
                p = solver.best_plan(t)
                if p is not None:
                    scored.append((p.gain / (1 + p.new_gates), p.gain, -p.new_gates, -len(scored), p))
            got = 0
            for s in sorted(scored, key=lambda s: s[:4], reverse=True):
                c2 = st.clone()
                _bump(stats, "expansions")
                if not apply_plan(c2, s[-1]):
                    continue
                children.setdefault(c2.x.tobytes(), c2)
                got += 1
                if got >= expand:
                    break
        if not children:
            stuck = True
            if rounds is not None:
                rounds.append({"wrong": best.wrong, "live": int(best.live.sum()), "depth": best.live_depth(),
                               "size": -1, "new_gates": 0, "min_size": -1, "sims": SIMS[0] - sims0, "stall": "rejected"})
            break
        beam = sorted(children.values(), key=lambda c: (c.wrong, int(c.live.sum())))[:beam_states]
        steps += 1
        if (beam[0].wrong, int(beam[0].live.sum())) < (best.wrong, int(best.live.sum())):
            best = beam[0]
        curve.append(beam[0].wrong)
        if rounds is not None:
            b = beam[0]
            rounds.append({"wrong": b.wrong, "live": int(b.live.sum()), "depth": b.live_depth(), "size": -1,
                           "new_gates": 0, "min_size": -1, "sims": SIMS[0] - sims0, "stall": ""})
    circ.adopt(best)
    return LoopResult(circ.wrong == 0, steps, 0, curve, 0, 0, stuck)


# ----------------------------------------------------------------------------------- one-gate candidates
def lit_cands(circ: Circuit, cell: int, exclude: Optional[set] = None):
    """(vals (N,) uint64, levels (N,), candidate literals (N,)) of the signals a root may read: the inputs and live
    cells in layers below it, both polarities (the output also takes the constants). Nodes in ``exclude`` are left
    out."""
    if circ.K != 1:
        raise ValueError("loop variants handle at most 6 inputs")
    n, W = circ.n, circ.W
    lim = circ.L + 1 if cell < 0 else cell // W + 1
    nodes = [nd for nd in list(range(1, 1 + n)) + [1 + n + c for c in np.flatnonzero(circ.live) if c // W + 1 < lim]
             if not exclude or nd not in exclude]
    mask = U(circ.imask)
    v = np.array([circ.wcols[nd, 0] for nd in nodes], dtype=U)
    lev = np.array([0 if nd <= n else (nd - 1 - n) // W + 1 for nd in nodes], dtype=np.int64)
    vals = np.stack([v, v ^ mask], 1).reshape(-1) if len(nodes) else np.zeros(0, U)
    levs = np.repeat(lev, 2)
    cands = np.stack([2 * np.array(nodes, np.int64), 2 * np.array(nodes, np.int64) + 1], 1).reshape(-1) \
        if len(nodes) else np.zeros(0, np.int64)
    if cell < 0:
        vals = np.concatenate([[U(0), mask], vals])
        levs = np.concatenate([[0, 0], levs])
        cands = np.concatenate([[0, 1], cands])
    return vals, levs, cands


def one_gate_options(circ: Circuit, cell: int, req, exclude: Optional[set] = None):
    """Every function of at most one gate at a root: (funcs (N,) uint64, local costs (N,), trees). One gate at a cell
    is a re-wire of the cell itself (no new gate); at the output it needs a free cell."""
    vals, levs, cands = lit_cands(circ, cell, exclude)
    bound = circ.L if cell < 0 else cell // circ.W + 1
    r0, r1 = U(req.req0), U(req.req1)
    mask = U(circ.imask)
    funcs, trees = [vals], [("lit", int(c)) for c in cands]
    if len(vals) >= 2:
        I, J = np.triu_indices(len(vals), 1)
        keep = ((cands[I] >> 1) != (cands[J] >> 1)) & ((cands[I] >> 1) > 0) & ((cands[J] >> 1) > 0)
        I, J = I[keep], J[keep]
        f = vals[I] & vals[J]
        ok = (f != 0) & (f != vals[I]) & (f != vals[J]) & (1 + np.maximum(levs[I], levs[J]) <= bound)
        I, J, f = I[ok], J[ok], f[ok]
        funcs += [f, f ^ mask]
        for neg in (False, True):
            trees += [("and", ("lit", int(cands[i])), ("lit", int(cands[j])), neg) for i, j in zip(I, J)]
    funcs = np.concatenate(funcs) if funcs else np.zeros(0, U)
    cost = popcount64(funcs & r0) + popcount64(~funcs & mask & r1)
    return funcs, cost, trees


def _target(circ: Circuit, cell: int) -> Target:
    if cell < 0:
        return Target("output", -1, circ.L + 1, circ.imask, circ.tt, circ.wrong)
    return Target("cell", cell, cell // circ.W + 1, 0, 0, 0)


def _plan(circ: Circuit, cell: int, tree) -> Plan:
    new = 0 if (cell >= 0 or tree[0] == "lit") else tree_cost(tree)
    return Plan(_target(circ, cell), tree, 0, new, exact=False)


def _current(circ: Circuit, cell: int) -> int:
    return circ.out if cell < 0 else int_of(circ.wcols[circ.cell_node(cell)])


# ---------------------------------------------------------------------------------------- sideways moves
def sideways_move(circ: Circuit, max_worse: int, stats: Optional[dict] = None, per_root: int = 4,
                  tries: int = 24) -> Optional[int]:
    """Install the best edit that leaves the wrong rows unchanged or worsens them by at most ``max_worse`` and changes
    the function of a live gate. Returns its new gates, or None (state unchanged)."""
    reqs = circ.requirements()
    f0 = circ.live_functions()
    before = circ.wrong
    cands = []
    for cell, r in reqs.items():
        cur = _current(circ, cell)
        cur_cost = r.cost(cur) - r.best_cost()
        funcs, cost, trees = one_gate_options(circ, cell, r)
        delta = cost - cur_cost
        ok = np.flatnonzero((funcs != U(cur)) & (delta >= 0) & (delta <= max_worse))
        _bump(stats, "sideways_candidates", len(ok))
        for i in ok[np.argsort(delta[ok], kind="stable")][:per_root]:
            cands.append((int(delta[i]), int(trees[i][0] != "lit" and cell < 0), cell, trees[i]))
    cands.sort(key=lambda c: c[:2])
    for delta, new, cell, tree in cands[:tries]:
        c2 = circ.clone()
        _bump(stats, "sideways_tries")
        if not apply_plan(c2, _plan(circ, cell, tree)):
            continue
        if c2.wrong - before > max_worse or c2.live_functions() == f0:
            continue
        circ.adopt(c2)
        _bump(stats, "sideways_moves")
        return new
    return None


# ------------------------------------------------------------------------------------------ joint edits
def fanout_nodes(circ: Circuit, cell: int) -> set:
    """Grid nodes of the live cells that read ``cell`` transitively."""
    out = {circ.cell_node(cell)}
    for c in np.flatnonzero(circ.live):
        if c <= cell:
            continue
        if (int(circ.x[2 * c]) >> 1) in out or (int(circ.x[2 * c + 1]) >> 1) in out:
            out.add(circ.cell_node(c))
    return out


def pair_candidates(circ: Circuit, cell: int, req, exclude: set, keep: int):
    funcs, cost, trees = one_gate_options(circ, cell, req, exclude)
    order = np.argsort(cost, kind="stable")
    seen, fs, ts = set(), [], []
    for i in order:
        f = int(funcs[i])
        if f in seen:
            continue
        seen.add(f)
        fs.append(funcs[i])
        ts.append(trees[i])
        if len(fs) >= keep:
            break
    return np.array(fs, dtype=U), ts


def joint_wrong(A: np.ndarray, B: np.ndarray, P: dict, mask: int) -> np.ndarray:
    """(len(A), len(B)) wrong rows when root 1 computes A[i] and root 2 computes B[j], from the joint pass masks."""
    m = U(mask)
    a, b = A[:, None], B[None, :]
    na, nb = ~a & m, ~b & m
    right = (na & nb & U(P[(0, 0)])) | (na & b & U(P[(0, 1)])) | (a & nb & U(P[(1, 0)])) | (a & b & U(P[(1, 1)]))
    return popcount64(~right & m)


def pair_move(circ: Circuit, top: int = 10, keep: int = 32, stats: Optional[dict] = None) -> Optional[int]:
    """Re-wire two roots together when that lowers the wrong rows. Returns 0 (no new gates) or None."""
    from .requirement import joint_pass
    aig, _, var_of_cell = live_aig(circ)
    reqs = circ.requirements()
    cells = sorted((t for t in circ.targets() if t.kind == "cell" and t.gain > 0), key=lambda t: (-t.gain, t.cell))
    roots = [t.cell for t in cells[:top]]
    fan = {c: fanout_nodes(circ, c) for c in roots}
    best = None
    for c1, c2 in combinations(roots, 2):
        excl = fan[c1] | fan[c2]
        A, ta = pair_candidates(circ, c1, reqs[c1], excl, keep)
        B, tb = pair_candidates(circ, c2, reqs[c2], excl, keep)
        if not len(A) or not len(B):
            continue
        P = joint_pass(aig, circ.tt, (var_of_cell[c1], var_of_cell[c2]))
        w = joint_wrong(A, B, P, circ.imask)
        _bump(stats, "pair_evaluations", w.size)
        i, j = np.unravel_index(int(np.argmin(w)), w.shape)
        if best is None or int(w[i, j]) < best[0]:
            best = (int(w[i, j]), c1, ta[i], c2, tb[j])
    _bump(stats, "pair_stalls")
    if best is None or best[0] >= circ.wrong:
        return None
    _bump(stats, "pair_exists")
    c2_ = circ.clone()
    if not (apply_plan(c2_, _plan(circ, best[1], best[2])) and apply_plan(c2_, _plan(circ, best[3], best[4]))):
        return None
    if c2_.wrong != best[0]:
        _bump(stats, "pair_mismatch")
    if c2_.wrong >= circ.wrong:
        return None
    _bump(stats, "pair_rows", circ.wrong - c2_.wrong)
    circ.adopt(c2_)
    _bump(stats, "pair_moves")
    return 0


# ------------------------------------------------------------------------------------------------ clean-up
def cleanup_pass(circ: Circuit, stats: Optional[dict] = None, tries: int = 3) -> int:
    """From the output down, replace a live gate by an existing signal or one gate over existing signals whose local
    cost is not above the gate's current one, when that leaves fewer live gates and no more wrong rows. Returns the
    live gates removed."""
    removed = 0
    reqs = circ.requirements()
    for c in sorted(np.flatnonzero(circ.live).tolist(), reverse=True):
        if not circ.live[c]:
            continue
        r = reqs[c]
        cur = _current(circ, c)
        cur_cost = r.cost(cur) - r.best_cost()
        funcs, cost, trees = one_gate_options(circ, c, r)
        now = (int(circ.x[2 * c]), int(circ.x[2 * c + 1]))
        ok = np.flatnonzero(cost <= cur_cost)
        lits = [i for i in ok if trees[i][0] == "lit"]
        gates = [i for i in ok if trees[i][0] != "lit" and {trees[i][1][1], trees[i][2][1]} != set(now)]
        done = False
        for group in (lits, gates):
            for i in sorted(group, key=lambda i: int(cost[i]))[:tries]:
                c2 = circ.clone()
                _bump(stats, "cleanup_tries")
                if not apply_plan(c2, _plan(circ, c, trees[i])):
                    continue
                d = int(circ.live.sum()) - int(c2.live.sum())
                if d > 0 and c2.wrong <= circ.wrong:
                    circ.adopt(c2)
                    removed += d
                    reqs = circ.requirements()
                    done = True
                    break
            if done:
                break
    _bump(stats, "cleanup_removed", removed)
    return removed
