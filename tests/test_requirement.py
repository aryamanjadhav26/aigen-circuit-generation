"""E071: one requirement definition for correct and faulty exteriors, the window teacher, and the loop's new
window cap and per-round log."""
import numpy as np
import pytest
import torch

from aigen.aig import AIG, full_mask, pi_tables
from aigen.graph.debug_loop import Circuit, Solver, int_of, ints_of, pc, run_loop, tree_cost
from aigen.graph.grid import FULL, GridSpec, allowed_mask, uniform_sample
from aigen.graph.requirement import (Requirement, aig_requirement, boundary_classes, classify, from_flip,
                                     joint_pass)
from aigen.graph.window_teacher import (enumerate_costs, literals_for, popcount64, prune, root_labels,
                                        teach_root)
from aigen.layered import Grid
from aigen.patch.holes import make_hole, windows


def random_aig(n, gates, seed):
    rng = np.random.default_rng(seed)
    a = AIG(n)
    for _ in range(gates):
        v = a.num_vars
        x, y = rng.choice(np.arange(1, v), size=2, replace=False)
        a.add_and(2 * int(x) + int(rng.integers(2)), 2 * int(y) + int(rng.integers(2)))
    a.outputs = [2 * (a.num_vars - 1) + int(rng.integers(2))]
    return a


def old_hole_requirement(aig, window):
    """make_hole's requirement before unification: flip the root, care = output changes, req = root value."""
    base, mask = aig.n + 1, full_mask(aig.n)
    root = base + window[-1]
    vals = aig.simulate_vars()
    fl = list(vals)
    fl[root] ^= mask
    for k in range(window[-1] + 1, aig.num_gates):
        a, b = aig.gates[k]
        fl[base + k] = (fl[a >> 1] ^ (mask if a & 1 else 0)) & (fl[b >> 1] ^ (mask if b & 1 else 0))
    o = aig.outputs[0]
    out0 = vals[o >> 1] ^ (mask if o & 1 else 0)
    out1 = fl[o >> 1] ^ (mask if o & 1 else 0)
    care = out0 ^ out1
    return care, vals[root] & care


@pytest.mark.parametrize("n", [3, 4])
def test_correct_exterior_reproduces_hole_requirement(n):
    for seed in range(20):
        a = random_aig(n, 8, seed)
        tt = a.simulate()[0]
        for w in windows(a, 3)[:15]:
            care, req = old_hole_requirement(a, w)
            r = aig_requirement(a, tt, a.n + 1 + w[-1])
            assert (r.care, r.req) == (care, req)
            assert r.neither == 0                       # a correct circuit has no unfixable rows
            h = make_hole(a, tt, w, 99)
            assert (h.care, h.req) == (care, req)


def test_wrong_exterior_asks_for_the_complement():
    """Output = NOT(root) by mistake: the parent-derived requirement keeps the root as it is (the stored
    reference passes it) but the target needs the complement; the unified requirement asks for that."""
    n = 2
    x0, x1 = pi_tables(n)
    a = AIG(n, [(2, 4)], [2 * 3 + 1])                   # root = x0 & x1, output = ~root (should be root)
    tt = x0 & x1
    care, req = old_hole_requirement(a, (0,))
    root_val = a.simulate_vars()[3]
    assert ((root_val ^ req) & care) == 0               # the reference satisfies the old requirement...
    assert a.simulate()[0] != tt                        # ...yet the circuit is wrong
    r = aig_requirement(a, tt, 3)
    assert r.care == care and r.req == (~root_val & full_mask(n)) & care
    assert r.cost(~root_val & full_mask(n)) == 0 and r.cost(root_val) == pc(care)


def test_neither_rows():
    """g2 = g1 & x0 is the output: where x0 = 0 the output is 0 whatever g1 is, so a target of 1 there is
    'neither' for g1; where x0 = 1 the output is g1, so the target's 0 there is 'required 0'."""
    n = 2
    x0, x1 = pi_tables(n)
    mask = full_mask(n)
    a = AIG(n, [(2, 4), (6, 2)], [2 * 4])
    r = aig_requirement(a, ~x0 & mask, 3)
    assert r.neither == ~x0 & mask and r.req0 == x0 and r.req1 == 0 and r.either == 0
    assert r.best_cost() == 2 and r.cost(0) == 2 and r.cost(mask) == 4


def test_from_flip_equals_forcing():
    n = 4
    rng = np.random.default_rng(1)
    for seed in range(20):
        a = random_aig(n, 10, seed)
        tt = int(rng.integers(0, 1 << 16))
        vals = a.simulate_vars()
        mask = full_mask(n)
        for k in range(a.num_gates):
            v = a.n + 1 + k
            fl = list(vals)
            fl[v] ^= mask
            for j in range(k + 1, a.num_gates):
                x, y = a.gates[j]
                fl[a.n + 1 + j] = (fl[x >> 1] ^ (mask if x & 1 else 0)) & (fl[y >> 1] ^ (mask if y & 1 else 0))
            o = a.outputs[0]
            out = vals[o >> 1] ^ (mask if o & 1 else 0)
            flip = fl[o >> 1] ^ (mask if o & 1 else 0)
            assert from_flip(vals[v], out, flip, tt, mask) == aig_requirement(a, tt, v)


def test_two_interacting_roots_are_a_relation():
    """out = g1 XOR-like combination: each root alone is 'either' on rows where the other can compensate, but
    the pair is constrained jointly."""
    n = 2
    x0, x1 = pi_tables(n)
    mask = full_mask(n)
    # g1 = x0 & x1 (var 3), g2 = ~x0 & ~x1 (var 4), out = ~(~g1 & ~g2) = g1 | g2 (XNOR)
    a = AIG(n, [(2, 4), (3, 5), (7, 9)], [2 * 5 + 1])
    tt = a.simulate()[0]
    jp = joint_pass(a, tt, [3, 4])
    r1, r2 = aig_requirement(a, tt, 3), aig_requirement(a, tt, 4)
    differs = 0
    for r in range(4):
        bit = 1 << r
        allowed = {k for k, m in jp.items() if m & bit}
        single1 = {0} if r1.req0 & bit else {1} if r1.req1 & bit else {0, 1}
        single2 = {0} if r2.req0 & bit else {1} if r2.req1 & bit else {0, 1}
        product = {(p, q) for p in single1 for q in single2}
        differs += allowed != product
    assert differs > 0                                  # single-root masks do not describe the pair
    # on the row x0 = x1 = 1 (target 1) any assignment with a 1 passes, but not (0, 0)
    bit = 1 << 3
    assert {k for k, m in jp.items() if m & bit} == {(0, 1), (1, 0), (1, 1)}


def test_boundary_aggregation_and_conflicts():
    n = 3
    x0, x1, x2 = pi_tables(n)
    mask = full_mask(n)
    # requirement: root = x2 on all rows (needs x2 to be read)
    req = Requirement(~x2 & mask, x2, 0, 0, mask)
    ok = boundary_classes(req, [x0, x2], n)
    assert ok["exact_possible"] and ok["least_cost"] == 0
    bad = boundary_classes(req, [x0, x1], n)                  # x2 invisible: every pattern conflicts
    assert not bad["exact_possible"] and len(bad["conflicts"]) == 4
    assert bad["least_cost"] == 4                             # each of 4 patterns: 1 row of each value
    # multiplicities: patterns over x0 alone hold 4 rows each, 2 needing 0 and 2 needing 1
    one = boundary_classes(req, [x0], n)
    assert sorted(tuple(v) for v in one["patterns"].values()) == [(2, 2, 0, 0), (2, 2, 0, 0)]
    assert one["least_cost"] == 4


def test_classify_partition():
    rng = np.random.default_rng(0)
    for _ in range(50):
        n = 4
        mask = full_mask(n)
        y0, y1, tt = (int(rng.integers(0, 1 << 16)) for _ in range(3))
        r = classify(y0, y1, tt, mask)
        assert r.req0 | r.req1 | r.either | r.neither == mask
        assert pc(r.req0) + pc(r.req1) + pc(r.either) + pc(r.neither) == 16
        for b in (0, mask, int(rng.integers(0, 1 << 16))):
            y = (y1 & b) | (y0 & ~b & mask)
            assert r.cost(b) == pc((y ^ tt) & mask)


# ------------------------------------------------------------------------------------- grid states
def random_state(grid, seed):
    spec = GridSpec.build(grid, "cpu")
    on = torch.ones(1, grid.L, grid.W, dtype=torch.bool)
    gen = torch.Generator().manual_seed(seed)
    return uniform_sample(allowed_mask(spec, on, FULL, False), gen)[0].numpy()


def test_loop_targets_are_required_rows():
    grid = Grid(4, 1, 5, 4)
    rng = np.random.default_rng(0)
    for seed in range(10):
        c = Circuit(grid, random_state(grid, seed), int(rng.integers(1, 1 << 16)))
        live = np.flatnonzero(c.live)
        if not len(live):
            continue
        _, flipped = c.simulate(c.x, live)
        obs = ints_of(flipped ^ c.wout)
        req_old = ints_of(c.wcols[1 + c.n + live] ^ c.werr)
        by = {t.cell: t for t in c.targets() if t.kind == "cell"}
        reqs = c.requirements()
        for cell, o, r in zip(live.tolist(), obs, req_old):
            assert by[cell].care == o and by[cell].req == r & o
            assert reqs[cell].care == o and reqs[cell].req == r & o


def test_popcount64():
    v = np.array([0, 1, 3, (1 << 64) - 1, 1 << 63], dtype=np.uint64)
    assert popcount64(v).tolist() == [0, 1, 2, 64, 1]


def brute_one_gate(vals, levs, vids, req0, req1, bound, mask):
    """Every 0- and 1-gate candidate by plain loops: (exact functions, best cost)."""
    best, exact = 1 << 30, set()
    cost = lambda f: pc(f & req0) + pc(~f & req1 & mask)  # noqa: E731
    for i, v in enumerate(vals):
        if levs[i] <= bound:
            c = cost(int(v))
            best = min(best, c)
            if c == 0:
                exact.add(int(v))
    for i in range(len(vals)):
        for j in range(i + 1, len(vals)):
            if vids[i] == vids[j] or 1 + max(levs[i], levs[j]) > bound:
                continue
            f = int(vals[i]) & int(vals[j])
            if f in (0, int(vals[i]), int(vals[j])):
                continue
            for g in (f, f ^ mask):
                c = cost(g)
                best = min(best, c)
                if c == 0:
                    exact.add(g)
    return exact, best


def test_enumerator_matches_brute_force():
    grid = Grid(3, 1, 4, 3)
    rng = np.random.default_rng(3)
    for seed in range(12):
        c = Circuit(grid, random_state(grid, seed), int(rng.integers(1, 255)))
        reqs = c.requirements()
        for cell, r in reqs.items():
            vals, levs, vids = literals_for(c, cell)
            bound = c.L if cell < 0 else cell // c.W + 1
            res = enumerate_costs(vals, levs, vids, r.req0, r.req1, bound, 1, c.imask, 1 << 20)
            exact, best = brute_one_gate(vals, levs, vids, r.req0, r.req1, bound, c.imask)
            assert set(int(f) for f in res["exact_funcs"]) == exact
            assert res["best_cost"] == best


def test_teacher_finds_the_erased_gate_and_pruning_is_a_subset():
    """Damage one live cell of a state whose output is right; the teacher at that cell finds an exact window
    (the cell's old function over the same signals), and pruning never finds more."""
    grid = Grid(4, 1, 5, 4)
    found = 0
    for seed in range(30):
        x = random_state(grid, seed)
        c0 = Circuit(grid, x, 0)
        c0 = Circuit(grid, x, c0.out)                   # target = what it computes: correct
        live = [k for k in np.flatnonzero(c0.live) if k // grid.W >= 1]
        if not live:
            continue
        cell = int(live[0])
        y = x.copy()
        y[2 * cell] = 2 * 1                             # rewire one fan-in to input 0
        c = Circuit(grid, y, c0.tt)
        if c.wrong == 0 or not c.live[cell]:
            continue
        r = c.requirements()[cell]
        full = teach_root(c, cell, r, max_gates=2)
        if full["cls"] == "clean":
            continue
        old = int_of(c0.wcols[1 + c0.n + cell])
        if r.cost(old) - r.best_cost() == 0:
            assert full["cls"] == "exact"
            found += 1
        small = teach_root(c, cell, r, max_gates=2, M=3)
        assert set(small["exact_funcs"].tolist()) <= set(full["exact_funcs"].tolist())
    assert found > 0


def test_window_cap_bounds_patch_size_and_rounds_log():
    grid = Grid(4, 1, 6, 4)
    rng = np.random.default_rng(5)
    for seed in range(6):
        x = random_state(grid, seed)
        tt = int(rng.integers(1, 1 << 16))
        for cap in (1, 2, 3):
            c = Circuit(grid, x, tt)
            s = Solver(c, 80, cap=cap)
            for t in c.targets():
                p = s.best_plan(t)
                if p is not None:
                    assert tree_cost(p.tree) <= cap
            c = Circuit(grid, x, tt)
            rounds = []
            res = run_loop(c, "oracle", "oracle", 5, 80, np.random.default_rng(0), cap=cap, rounds=rounds)
            sizes = [r["size"] for r in rounds if not r["stall"]]
            assert all(0 <= s <= cap for s in sizes)
            assert all(0 <= r["min_size"] <= r["size"] for r in rounds if not r["stall"])
            assert [r["wrong"] for r in rounds if not r["stall"]] == res.wrong_curve[1:]
            if res.stuck:
                assert rounds[-1]["stall"] in ("cap", "placement", "rejected", "no_window")
        c = Circuit(grid, x, tt)
        res = run_loop(c, "heuristic", "oracle", 5, 80, np.random.default_rng(0))
        assert res.wrong_curve == sorted(res.wrong_curve, reverse=True)


def test_root_labels_installed_gain():
    grid = Grid(4, 1, 6, 4)
    rng = np.random.default_rng(2)
    for seed in range(5):
        c = Circuit(grid, random_state(grid, seed), int(rng.integers(1, 1 << 16)))
        lab = root_labels(c, cap=3)
        assert -1 in lab and set(lab) - {-1} == set(np.flatnonzero(c.live).tolist())
        for k, v in lab.items():
            assert 0 <= v["gain"] <= c.wrong
            if v["cls"] == "exact" and v.get("placed"):
                assert v["gain"] >= v["reach"]
