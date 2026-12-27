"""Decomposition with choices (aigen/decompose.py, E102) and frontier placement (aigen/eval/frontier.py, E101)."""
import math
import os
import random
import sys

import numpy as np
import pytest

from aigen import abc as ABC
from aigen.aig import full_mask, pi_tables
from aigen.decompose import Decomposer, leaf_table, search, support
from aigen.eval import frontier as FR

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

needs_abc = pytest.mark.skipif(not ABC.have_abc(), reason="ABC binary not built")


# ------------------------------------------------------------------ frontier
def test_pareto_and_hypervolume():
    pts = [(10, 5), (12, 4), (11, 6), (15, 3), (12, 5)]
    assert FR.pareto(pts) == [(10, 5), (12, 4), (15, 3)]
    # box (20, 8): (12-10)*(8-5) + (15-12)*(8-4) + (20-15)*(8-3) = 6 + 12 + 25
    assert FR.hypervolume(pts, (20, 8)) == 43
    assert FR.hypervolume([(25, 1)], (20, 8)) == 0


def test_place_gaps_and_domination():
    pts = [(10, 5), (12, 4)]
    r = FR.place(11, 4, pts, (20, 8))
    assert r["size_gap"] == -1 and r["depth_gap"] == -1 and r["dominated"] == 0
    assert r["hv_gain"] > 0
    r = FR.place(13, 6, pts, (20, 8))
    assert r["dominated"] == 1 and r["size_gap"] == 3 and r["depth_gap"] == 2 and r["hv_gain"] == 0
    r = FR.place(9, 3, pts, (20, 8))
    assert math.isnan(r["size_gap"]) and math.isnan(r["depth_gap"]) and r["beyond_depth"] == 1


def test_score_budgets():
    abc = {"fast": {"gates": np.array([20.]), "depth": np.array([5.]), "secs": np.array([0.1]), "ok": np.array([True])},
           "slow": {"gates": np.array([10.]), "depth": np.array([6.]), "secs": np.array([5.0]), "ok": np.array([True])}}
    G, D, S = np.array([15.]), np.array([6.]), np.array([1.0])
    assert FR.score(G, D, S, abc, None)["dominated"][0] == 1          # the slow script dominates it
    assert FR.score(G, D, S, abc, "matched")["dominated"][0] == 0     # but is slower than the construction
    assert FR.score(G, D, S, abc, 0.01)["size_gap"][0] == -5          # nothing fits: the fastest script is used


# ------------------------------------------------------------------ decomposition helpers
def test_support_and_leaf_table():
    n = 6
    p = pi_tables(n)
    f = (p[1] & p[4]) ^ p[5]
    assert support(f, n) == [1, 4, 5]
    g, vars_ = leaf_table(f, [1, 4, 5], n)
    assert vars_[:3] == [1, 4, 5] and len(vars_) == 4
    for r in range(1 << n):
        r4 = sum(((r >> v) & 1) << j for j, v in enumerate(vars_))
        assert (f >> r) & 1 == (g >> r4) & 1


@pytest.fixture(scope="module")
def leaf():
    if not ABC.have_abc():
        pytest.skip("ABC binary not built")
    from prepare_leaf_refs import build_library, leaf_circuit
    lib = build_library()
    cache = {}

    def fn(g):
        if g not in cache:
            cache[g] = leaf_circuit(g, lib)
        return cache[g]
    return fn


@needs_abc
@pytest.mark.parametrize("n", [6, 7, 8])
def test_every_arm_is_exact_and_search_never_worse_than_rule(leaf, n):
    rng = random.Random(n)
    for _ in range(3 if n < 8 else 1):
        t = rng.getrandbits(1 << n)
        for care in (False, True):
            dec = Decomposer(n, leaf, care)
            rule, k0 = search(dec, t, 0)
            assert k0 == 1 and rule.aig.simulate() == [t]
            for w in (1, 4) if n < 8 else (1,):
                best, k = search(dec, t, w)
                assert best.aig.simulate() == [t]
                assert best.key <= rule.key and k > 1


@needs_abc
def test_plan_replays_and_rule_takes_first_option(leaf):
    rng = random.Random(3)
    n = 6
    t = rng.getrandbits(1 << n)
    dec = Decomposer(n, leaf, True)
    r = dec.run(t)
    assert all(d == o[0] for d, o in zip(r.decisions, r.offered))
    best, _ = search(dec, t, 2)
    again = dec.run(t, best.decisions)
    assert again.aig.gates == best.aig.gates and again.decisions == best.decisions
    with pytest.raises(ValueError):
        dec.run(t, [("split", 99)])


@needs_abc
def test_care_reuse_exact_on_structured_functions(leaf):
    # functions with shared sub-functions across cofactors, where reuse decisions are frequent
    n = 6
    p, m = pi_tables(n), full_mask(n)
    a4 = p[0] & p[1] & p[2] & p[3]
    x = p[0] ^ p[1] ^ p[2]
    fs = [(p[5] & a4 & p[4]) | ((m ^ p[5]) & a4),
          (p[5] & (x | p[4])) | ((m ^ p[5]) & (x & p[3])),
          (p[4] & x) ^ (p[5] & a4)]
    for f in fs:
        for care in (False, True):
            for w in (0, 1, 4):
                assert search(Decomposer(n, leaf, care), f, w)[0].aig.simulate() == [f]


@needs_abc
def test_constructions_pass_abc_equivalence(leaf):
    rng = random.Random(5)
    n = 7
    ts = [rng.getrandbits(1 << n) for _ in range(3)]
    circs = [search(Decomposer(n, leaf, True), t, 1)[0].aig for t in ts]
    assert ABC.cec_many(circs, ts) == len(ts)


@needs_abc
def test_frontier_script_on_a_tiny_batch():
    from abc_frontier import _synth_job
    rng = random.Random(7)
    ts = [rng.getrandbits(64) for _ in range(2)]
    k, g, d, s, err = _synth_job((0, "strash; resyn2", 6, ts, 60))
    assert err == "" and len(g) == 2 and all(x > 0 for x in g) and s > 0
    k, g, d, s, err = _synth_job((1, "strash; not_a_command", 6, ts, 60))
    assert g is None and err


# ------------------------------------------------------------------ E103: wider beams and the depth-first key
@needs_abc
def test_depth_key_and_wide_beam_are_exact(leaf):
    rng = random.Random(11)
    n = 6
    t = rng.getrandbits(1 << n)
    dec = Decomposer(n, leaf, True)
    rule, _ = search(dec, t, 0, "depth")
    for w in (1, 4):
        r, _ = search(dec, t, w, "depth")
        assert r.aig.simulate() == [t] and (r.depth, r.gates) <= (rule.depth, rule.gates)
    wide, k = search(dec, t, 16)
    assert wide.aig.simulate() == [t] and wide.key <= rule.key and k > 1
    with pytest.raises(KeyError):
        search(dec, t, 1, "area")


def test_depth_contrasts_and_decision_key():
    import decomp_headroom as DH
    T = 50
    rng = np.random.default_rng(0)

    def arm(g, d):
        x = {"gates": g + rng.normal(0, 0.1, T), "depth": d + rng.normal(0, 0.1, T), "secs": np.ones(T)}
        return {"raw": x, "clean": x, "plans": np.ones(T), "cec": (1, 1)}
    arms = {"a": arm(100, 12), "b": arm(110, 10)}
    cfg = {"contrasts": [["a", "b"]], "depth_contrasts": [["a", "b"]], "primary": ["a", "b"],
           "primary_min_gates": 0.5, "primary_min_share": 0.01}
    r = DH.summarize(cfg, "X", 8, arms, {"gates": np.full(T, 120.), "depth": np.full(T, 11.)}, None)
    assert r["primary"]["meets"] and abs(r["contrasts"]["a - b (raw)"]["diff"] + 10) < 0.2
    assert abs(r["depth_contrasts"]["a - b (raw)"]["diff"] - 2) < 0.2
    assert any("contrast (depth)" in line for line in DH.report(r))


# ------------------------------------------------------------------ E104: &deepsyn from a decomposition start
@needs_abc
def test_deepsyn_from_start_circuits():
    import abc_frontier as AF
    import deepsyn_start as DS
    rng = random.Random(13)
    n = 6
    ts = [rng.getrandbits(1 << n) for _ in range(2)]
    for spec in ({"kind": "abc", "script": "strash; resyn2"}, {"kind": "decompose", "care": True, "width": 1}):
        got = DS._start_job((n, spec, ts))
        assert [a.simulate() for a, _ in got] == [[t] for t in ts] and all(s >= 0 for _, s in got)
        circs = [(a.gates, a.outputs[0]) for a, _ in got]
        k, g, d, s, err = AF._opt_job((0, DS.deepsyn_body(1), n, circs, ts, 120))
        assert err == "" and len(g) == 2 and s >= 1.0          # &deepsyn ran for its time limit


def test_deepsyn_summary_primary_and_reproducibility():
    import deepsyn_start as DS
    T = 40
    ok = np.ones(T, bool)
    arm = lambda g, start, s: {"gates": np.full(T, g, float), "depth": np.full(T, 9.), "secs": np.full(T, float(s)),  # noqa: E731
                               "ok": ok, "errors": [], "start": start, "secs_limit": s}
    arms = {"pla@20": arm(100, "pla", 20), "beam4@20": arm(97, "beam4", 20)}
    arms["beam4@20"]["gates"][:5] = 99
    starts = {"pla": None, "beam4": ([], np.full(T, 98.), np.full(T, 12.), np.full(T, 0.5))}
    abc = {"deepsyn20": {"gates": np.full(T, 100.), "depth": np.full(T, 9.), "secs": np.full(T, 20.), "ok": ok}}
    cfg = {"contrasts": [["beam4@20", "pla@20"]], "primary": ["beam4@20", "pla@20"],
           "primary_min_gates": 0.5, "primary_min_share": 0.01}
    r = DS.summarize(cfg, "X", 8, starts, arms, abc)
    assert r["primary"]["meets"] and r["e101"]["pla@20"]["diff"] == 0
    assert r["arms"]["beam4@20"]["worse_than_start"] == 5 / T
    assert r["arms"]["beam4@20"]["below_fewest_abc"] == 1.0
    assert r["frontier"]["beam4@20 (matched)"]["dominated"]["diff"] == 0
    assert any("Primary contrast" in line for line in DS.report(r))
