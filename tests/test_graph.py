"""G0 gate for the whole-graph generator: reference encoding round-trips in both grid
modes, GPU simulation agrees with the AIG simulator, random states stay within the
budget / shape, the network is equivariant to reordering cells inside a layer, the loss
ignores the order of a cell's two inputs, and sampled states are legal."""
import random

import numpy as np
import pytest
import torch

from aigen.aig import AIG
from aigen.data.store import save_refs
from aigen.graph.evaluate import solved_within, widen_shapes
from aigen.graph.flow import fix_reward, sample, wire_loss
from aigen.graph.grid import (BUDGET, FULL, SHAPE, GridSpec, allowed_mask, diagnose, encode_ref, fill_free_cells,
                              rewire_gains, simulate, uniform_sample)
from aigen.graph.net import GraphNet, GraphNetConfig
from aigen.graph.train import collate, grid_meta, make_example, meta_grid, step_loss
from aigen.layered import decode
from aigen.model.train_data import load_refset

MODES = [(SHAPE, True), (SHAPE, False), (BUDGET, False)]


def random_refs(tmp_path, n=4, count=40, seed=0):
    rng = random.Random(seed)
    aigs, tts = [], []
    while len(aigs) < count:
        a = AIG(n)
        for _ in range(rng.randrange(2, 12)):
            hi = 2 * (n + 1 + a.num_gates)
            a.add_and(rng.randrange(2, hi), rng.randrange(2, hi))
        a.outputs = [rng.randrange(2 * (n + 1), 2 * (n + 1 + a.num_gates))]
        a = a.prune()
        if a.num_gates:
            aigs.append(a)
            tts.append(a.simulate())
    path = str(tmp_path / "refs.npz")
    save_refs(path, n, tts, aigs, list(range(count)))
    return load_refset(path, cache=False)


def meta_for(rs, mode, prev_rule):
    m = grid_meta(rs, {"grid_mode": mode, "prev_rule": prev_rule, "grid": {"width_quantile": 1.0}})
    m["steps"] = 3
    return m


def tiny_net(meta, feedback="none"):
    torch.manual_seed(0)
    return GraphNet(GraphNetConfig(n=meta["n"], m=meta["m"], L=meta["L"], W=meta["W"], d=32, de=16, dy=16,
                                   heads=4, layers=2, ff=64, ff_e=32, dropout=0.0, feedback=feedback)).eval()


def batch(rs, meta, rng, k=16):
    g = meta_grid(meta)
    ex = [make_example(rs, i % len(rs), g, meta, rng, augment=False) for i in range(k)]
    return collate([e for e in ex if e is not None])


@pytest.mark.parametrize("mode,prev_rule", MODES)
def test_encode_roundtrip_and_legal(tmp_path, mode, prev_rule):
    rs = random_refs(tmp_path)
    meta = meta_for(rs, mode, prev_rule)
    g = meta_grid(meta)
    spec = GridSpec.build(g, "cpu")
    rng = np.random.default_rng(0)
    for i in range(len(rs)):
        G = int(rs.num_gates[i])
        D = int(rs.layer[i, :G].max())
        for b in ([D] if mode == SHAPE else range(D, g.L + 1)):
            x1, cell_on = encode_ref(rs.gates[i, :G], rs.layer[i, :G], rs.outs[i], g, mode, b, prev_rule, rng)
            a = decode(x1, g)
            truth = [int("".join(str(int(v)) for v in rs.tt[i, j][::-1]), 2) for j in range(rs.m)]
            assert a.simulate() == truth
            assert a.num_gates == G and a.depth() <= b
            A = allowed_mask(spec, torch.from_numpy(cell_on)[None], mode, prev_rule)[0]
            assert A[torch.arange(g.num_vars), torch.from_numpy(x1)].all()
            if mode == SHAPE:
                assert cell_on.sum() == G


@pytest.mark.parametrize("mode,prev_rule", MODES)
def test_simulation_matches_decode_on_random_states(tmp_path, mode, prev_rule):
    rs = random_refs(tmp_path)
    meta = meta_for(rs, mode, prev_rule)
    g = meta_grid(meta)
    spec = GridSpec.build(g, "cpu")
    b = batch(rs, meta, np.random.default_rng(1), 32)
    A = allowed_mask(spec, b["cell_on"], mode, prev_rule)
    x = uniform_sample(A, torch.Generator().manual_seed(0))
    _, outs, used = simulate(spec, x, b["cell_on"])
    for i in range(x.shape[0]):
        full = decode(x[i].numpy(), g, prune=False)
        sim = full.simulate()[0]
        assert sim == sum(int(v) << r for r, v in enumerate(outs[i, 0].tolist()))
        assert full.num_gates == int(used[i].sum())
        assert full.prune().depth() <= int(b["budget"][i])
        if mode == SHAPE:
            assert int(used[i].sum()) == int(b["cell_on"][i].sum())   # every given cell is a gate


def test_network_equivariant_to_cell_order(tmp_path):
    rs = random_refs(tmp_path)
    meta = meta_for(rs, BUDGET, False)
    g = meta_grid(meta)
    spec = GridSpec.build(g, "cpu")
    net = tiny_net(meta)
    b = batch(rs, meta, np.random.default_rng(2), 4)
    A = allowed_mask(spec, b["cell_on"], BUDGET, False)
    x = uniform_sample(A, torch.Generator().manual_seed(3))
    # permute the cells of every layer
    n, L, W, S = g.n, g.L, g.W, g.num_src
    rng = np.random.default_rng(4)
    node_perm = np.arange(g.num_nodes)                 # new node -> old node
    for l in range(L):
        base = 1 + n + l * W
        node_perm[base:base + W] = base + rng.permutation(W)
    old_to_new = np.argsort(node_perm)
    var_perm = np.array([2 * (node_perm[c] - 1 - n) + s for c in range(1 + n, S) for s in (0, 1)]
                        + list(range(2 * L * W, g.num_vars)))             # new var -> old var
    cand_map = np.array([2 * old_to_new[v] + p for v in range(S) for p in (0, 1)] + [g.null])  # old -> new
    cand_perm = np.argsort(cand_map)                                      # new cand -> old cand
    cm, vp, cp = torch.from_numpy(cand_map), torch.from_numpy(var_perm), torch.from_numpy(cand_perm)
    x2 = cm[x[:, vp]]
    t = torch.full((x.shape[0],), 0.3)
    with torch.no_grad():
        lg1 = net(spec, x, b["cell_on"], b["tt"], t, b["budget"])
        lg2 = net(spec, x2, b["cell_on"], b["tt"], t, b["budget"])
    assert torch.allclose(lg1[:, vp][:, :, cp], lg2, atol=1e-4)


def test_loss_ignores_input_order(tmp_path):
    rs = random_refs(tmp_path)
    meta = meta_for(rs, BUDGET, False)
    g = meta_grid(meta)
    spec = GridSpec.build(g, "cpu")
    b = batch(rs, meta, np.random.default_rng(5), 8)
    A = allowed_mask(spec, b["cell_on"], BUDGET, False)
    logits = torch.randn(A.shape)
    x1 = b["x1"]
    x1s = x1.clone()
    LW = spec.LW
    x1s[:, 0:2 * LW:2], x1s[:, 1:2 * LW:2] = x1[:, 1:2 * LW:2], x1[:, 0:2 * LW:2]
    l1, _ = wire_loss(spec, logits, A, x1, b["cell_on"])
    l2, _ = wire_loss(spec, logits, A, x1s, b["cell_on"])
    assert torch.allclose(l1, l2)


@pytest.mark.parametrize("mode,prev_rule", MODES)
def test_sampler_states_are_legal(tmp_path, mode, prev_rule):
    rs = random_refs(tmp_path)
    meta = meta_for(rs, mode, prev_rule)
    g = meta_grid(meta)
    spec = GridSpec.build(g, "cpu")
    net = tiny_net(meta)
    b = batch(rs, meta, np.random.default_rng(6), 8)
    greedy = torch.zeros(b["x1"].shape[0], dtype=torch.bool)
    greedy[0] = True
    x = sample(net, spec, b["cell_on"], b["tt"], b["budget"], mode, prev_rule, steps=4, greedy=greedy,
               generator=torch.Generator().manual_seed(0))
    A = allowed_mask(spec, b["cell_on"], mode, prev_rule)
    assert A.gather(2, x[:, :, None]).all()
    for i in range(x.shape[0]):
        assert decode(x[i].numpy(), g).depth() <= int(b["budget"][i])


class StubNet(torch.nn.Module):
    """Always predicts the given wires, so every step's guess is that circuit."""

    def __init__(self, x1, feedback="none"):
        super().__init__()
        self.x1 = x1
        self.cfg = type("C", (), {"feedback": feedback})()

    def forward(self, spec, x, cell_on, tt, t, budget, guess=None, fb_on=None):
        lg = torch.zeros(x.shape[0], spec.V, spec.C)
        return lg.scatter(2, self.x1[:, :, None], 50.0)


def test_trace_finds_the_first_correct_guess(tmp_path):
    rs = random_refs(tmp_path)
    meta = meta_for(rs, BUDGET, False)
    g = meta_grid(meta)
    spec = GridSpec.build(g, "cpu")
    b = batch(rs, meta, np.random.default_rng(7), 6)
    trace = {}
    sample(StubNet(b["x1"]), spec, b["cell_on"], b["tt"], b["budget"], BUDGET, False, steps=5,
           generator=torch.Generator().manual_seed(0), trace=trace)
    assert (trace["first_match"] == 0).all() and (trace["match_steps"] == 5).all()
    assert (trace["wrong_curve"] == 0).all()
    wrong_tt = ~b["tt"]                                 # the guess never computes the complement
    trace = {}
    sample(StubNet(b["x1"]), spec, b["cell_on"], wrong_tt, b["budget"], BUDGET, False, steps=5,
           generator=torch.Generator().manual_seed(0), trace=trace)
    assert (trace["first_match"] == -1).all() and (trace["match_steps"] == 0).all()
    assert (trace["wrong_curve"] == (1 << g.n)).all()


@pytest.mark.parametrize("feedback", ["none", "wiring", "nodes"])
def test_tracing_does_not_change_samples(tmp_path, feedback):
    rs = random_refs(tmp_path)
    meta = meta_for(rs, BUDGET, False)
    spec = GridSpec.build(meta_grid(meta), "cpu")
    net = tiny_net(meta, feedback)
    b = batch(rs, meta, np.random.default_rng(8), 6)
    run = lambda tr: sample(net, spec, b["cell_on"], b["tt"], b["budget"], BUDGET, False, steps=4,  # noqa: E731
                            generator=torch.Generator().manual_seed(1), trace=tr)
    assert torch.equal(run(None), run({}))


def test_solved_within_counts_calls_in_order():
    exact = np.array([[0, 1, 1], [0, 0, 0], [1, 0, 0]])
    calls = np.array([[100, 30, 5], [100, 100, 100], [100, 100, 100]])
    assert solved_within(exact, calls, 100).tolist() == [False, False, True]
    assert solved_within(exact, calls, 130).tolist() == [True, False, True]


def eval_grid(g, wires, on, row, cell=None, value=None):
    """Plain-Python evaluation of one grid state on one row; optionally force one cell's value.
    Independent of ``simulate``, so the diagnosis tests compare two implementations."""
    val = {0: 0}
    for i in range(g.n):
        val[1 + i] = (row >> i) & 1
    lit = lambda c: val[c >> 1] ^ (c & 1)                  # noqa: E731
    for k in range(g.L * g.W):
        a, b = int(wires[2 * k]), int(wires[2 * k + 1])
        v = lit(a) & lit(b) if on[k] and a != g.null and b != g.null else 0
        val[1 + g.n + k] = value if k == cell else v
    return lit(int(wires[2 * g.L * g.W]))


@pytest.mark.parametrize("mode,prev_rule", MODES)
def test_diagnosis_matches_flipping_each_cell_by_hand(tmp_path, mode, prev_rule):
    rs = random_refs(tmp_path)
    meta = meta_for(rs, mode, prev_rule)
    g = meta_grid(meta)
    spec = GridSpec.build(g, "cpu")
    b = batch(rs, meta, np.random.default_rng(13), 6)
    A = allowed_mask(spec, b["cell_on"], mode, prev_rule)
    x = uniform_sample(A, torch.Generator().manual_seed(4))
    tt = torch.rand(b["tt"].shape, generator=torch.Generator().manual_seed(5)) < 0.5
    dg = diagnose(spec, x, b["cell_on"], tt)
    cols, outs, used = simulate(spec, x, b["cell_on"])
    R, LW = tt.shape[-1], g.L * g.W
    for i in range(x.shape[0]):
        on = b["cell_on"][i].reshape(-1).numpy()
        for k in range(LW):
            for r in range(R):
                s = int(cols[i, 1 + g.n + k, r])
                base = eval_grid(g, x[i], on, r)
                assert base == int(outs[i, 0, r])
                changed = eval_grid(g, x[i], on, r, cell=k, value=1 - s) != base
                assert bool(dg["obs"][i, k, r]) == (changed and bool(used[i, k]))
                wrong = base != int(tt[i, 0, r])
                assert bool(dg["fix"][i, k, r]) == (wrong and bool(dg["obs"][i, k, r]))
                assert bool(dg["brk"][i, k, r]) == (not wrong and bool(dg["obs"][i, k, r]))


def test_required_value_repairs_the_rows_it_cares_about(tmp_path):
    """Giving a cell its required value makes the output right on every row it observes, and
    a cell flagged as a single-point repair really fixes the whole circuit."""
    rs = random_refs(tmp_path)
    meta = meta_for(rs, SHAPE, True)
    g = meta_grid(meta)
    spec = GridSpec.build(g, "cpu")
    b = batch(rs, meta, np.random.default_rng(14), 12)
    x, cell_on = b["x1"].clone(), b["cell_on"]
    tt = b["tt"].clone()
    tt[:, :, ::5] = ~tt[:, :, ::5]                         # a reference with some rows made wrong
    dg = diagnose(spec, x, cell_on, tt)
    R, LW = tt.shape[-1], g.L * g.W
    seen = 0
    for i in range(x.shape[0]):
        on = cell_on[i].reshape(-1).numpy()
        for k in range(LW):
            for r in range(R):
                if dg["obs"][i, k, r]:
                    assert eval_grid(g, x[i], on, r, cell=k, value=int(dg["req"][i, k, r])) == int(tt[i, 0, r])
            if dg["rect"][i, k]:
                seen += 1
                for r in range(R):
                    keep = int(simulate(spec, x[i:i + 1], cell_on[i:i + 1])[0][0, 1 + g.n + k, r])
                    v = int(dg["req"][i, k, r]) if dg["obs"][i, k, r] else keep
                    assert eval_grid(g, x[i], on, r, cell=k, value=v) == int(tt[i, 0, r])
    assert seen > 0


@pytest.mark.parametrize("mode,prev_rule", MODES)
def test_rewire_gains_match_making_each_edit(tmp_path, mode, prev_rule):
    """Every legal single-wire edit is really made and resimulated, and must match the formula."""
    rs = random_refs(tmp_path)
    meta = meta_for(rs, mode, prev_rule)
    g = meta_grid(meta)
    spec = GridSpec.build(g, "cpu")
    b = batch(rs, meta, np.random.default_rng(18), 4)
    A = allowed_mask(spec, b["cell_on"], mode, prev_rule)
    x = uniform_sample(A, torch.Generator().manual_seed(8))
    tt = torch.rand(b["tt"].shape, generator=torch.Generator().manual_seed(9)) < 0.5
    gains, wrong = rewire_gains(spec, x, b["cell_on"], tt)
    _, outs, used = simulate(spec, x, b["cell_on"])
    assert torch.equal(wrong, (outs ^ tt).sum((1, 2)))
    legal = allowed_mask(spec, b["cell_on"], BUDGET, False)[:, :, :2 * g.num_src]
    LW = g.L * g.W
    checked = 0
    for i in range(x.shape[0]):
        edits = []
        for v in range(g.num_vars):
            if v < 2 * LW and not used[i, v // 2]:
                assert not gains[i, v].any()
                continue
            for c in torch.nonzero(legal[i, v]).flatten().tolist():
                e = x[i].clone()
                e[v] = c
                edits.append((v, c, e))
        ex = torch.stack([e for _, _, e in edits])
        on = b["cell_on"][i:i + 1].expand(len(edits), -1, -1)
        _, o, _ = simulate(spec, ex, on)
        after = (o ^ tt[i:i + 1]).sum((1, 2))
        for k, (v, c, _) in enumerate(edits):
            assert int(gains[i, v, c]) == int(wrong[i] - after[k]), (i, v, c)
        checked += len(edits)
    assert checked > 100


def test_fix_reward_prefers_fixing_rewires(tmp_path):
    rs = random_refs(tmp_path)
    meta = meta_for(rs, SHAPE, False)
    spec = GridSpec.build(meta_grid(meta), "cpu")
    b = batch(rs, meta, np.random.default_rng(19), 8)
    x1, cell_on = b["x1"], b["cell_on"]
    A = allowed_mask(spec, cell_on, SHAPE, False)
    guess = x1.clone()
    tt = b["tt"].clone()
    tt[:, :, 0] = ~tt[:, :, 0]                             # the reference is now wrong on one row
    gains, _ = rewire_gains(spec, guess, cell_on, tt)
    S2 = gains.shape[2]
    bonus = torch.zeros(A.shape)
    bonus[:, :, :S2] = gains.float() * 100
    best = fix_reward(spec, bonus, A, guess, cell_on, tt)
    worst = fix_reward(spec, -bonus, A, guess, cell_on, tt)
    assert (best > worst).any() and (best >= worst).all()
    logits = (bonus * 1e-3).requires_grad_(True)           # the x100 logits are saturated: no gradient
    fix_reward(spec, logits, A, guess, cell_on, tt).mean().backward()
    assert logits.grad.abs().sum() > 0


def test_training_step_with_fix_reward(tmp_path):
    rs = random_refs(tmp_path)
    meta = meta_for(rs, SHAPE, True)
    spec = GridSpec.build(meta_grid(meta), "cpu")
    net = tiny_net(meta, "gains")
    net.train()
    b = batch(rs, meta, np.random.default_rng(20), 8)
    loss, info = step_loss(net, spec, meta, b, torch.device("cpu"), p_fb=1.0, reward_weight=5.0, reward_tmin=0.0)
    loss.backward()
    assert torch.isfinite(loss) and np.isfinite(info["fix_reward"])
    assert net.fb_gain.weight.grad is not None


def test_full_mode_never_null_and_loss_skips_free_cells(tmp_path):
    rs = random_refs(tmp_path)
    meta = meta_for(rs, FULL, False)
    g = meta_grid(meta)
    spec = GridSpec.build(g, "cpu")
    b = batch(rs, meta, np.random.default_rng(21), 8)
    A = allowed_mask(spec, b["cell_on"], FULL, False)
    var_on = torch.cat([b["cell_on"].reshape(8, -1).repeat_interleave(2, 1), torch.ones(8, g.m, dtype=torch.bool)], 1)
    assert not (A[:, :, g.null] & var_on).any()                   # no existing cell may be NULL
    x1, target_on = fill_free_cells(spec, b["x1"], A)
    assert A.gather(2, x1[:, :, None]).all()
    assert target_on.sum() == sum(int(rs.num_gates[i % len(rs)]) for i in range(8))
    for k in range(8):                                            # filling free cells keeps the function
        _, outs, _ = simulate(spec, b["x1"][k:k + 1], b["cell_on"][k:k + 1])
        _, filled, _ = simulate(spec, x1[k:k + 1], b["cell_on"][k:k + 1])
        assert (outs == filled).all()
    logits = torch.randn(8, g.num_vars, g.num_cand)
    other = logits.clone()
    free = (var_on & (b["x1"] == g.null))
    other[free] = torch.randn_like(other[free])
    assert wire_loss(spec, logits, A, x1, target_on)[0] == wire_loss(spec, other, A, x1, target_on)[0]


def test_full_mode_every_existing_cell_is_used(tmp_path):
    rs = random_refs(tmp_path)
    meta = meta_for(rs, FULL, False)
    g = meta_grid(meta)
    spec = GridSpec.build(g, "cpu")
    b = batch(rs, meta, np.random.default_rng(22), 8)
    A = allowed_mask(spec, b["cell_on"], FULL, False)
    x1, _ = fill_free_cells(spec, b["x1"], A)
    _, _, used = simulate(spec, x1, b["cell_on"])
    assert (used == b["cell_on"].reshape(8, -1)).all()


def test_full_mode_training_and_sampling_are_legal(tmp_path):
    rs = random_refs(tmp_path)
    meta = meta_for(rs, FULL, False)
    spec = GridSpec.build(meta_grid(meta), "cpu")
    net = tiny_net(meta, "gains")
    net.train()
    b = batch(rs, meta, np.random.default_rng(23), 8)
    loss, _ = step_loss(net, spec, meta, b, torch.device("cpu"), check_legal=True, p_fb=1.0, reward_weight=15.0,
                        reward_tmin=0.0)
    loss.backward()
    assert torch.isfinite(loss)
    net.eval()
    x = sample(net, spec, b["cell_on"], b["tt"], b["budget"], FULL, False, steps=3,
               generator=torch.Generator().manual_seed(0))
    assert allowed_mask(spec, b["cell_on"], FULL, False).gather(2, x[:, :, None]).all()


def test_widen_shapes_add_cells_within_the_depth():
    cell_on = np.zeros((2, 4, 3), dtype=bool)
    cell_on[0, 0, :2] = cell_on[0, 1, 0] = True
    cell_on[1, 0, :3] = cell_on[1, 1, :3] = True                   # no room left in its layers
    budget = np.array([2, 2])
    for variant, extra in (("plus1", 1), ("plus2", 2)):
        out = widen_shapes(cell_on, budget, variant)
        assert out[0].sum() == cell_on[0].sum() + extra and not out[0, 2:].any()
        assert (out[0] >= cell_on[0]).all() and (out[1] == cell_on[1]).all()
        assert (np.diff(out[0].astype(int), axis=1) <= 0).all()    # existing cells stay packed at the front
    assert widen_shapes(cell_on, budget, "depth_only")[0, :2].all()
    assert not widen_shapes(cell_on, budget, "depth_only")[0, 2:].any()


def test_gain_channels_line_up_with_the_wires(tmp_path):
    rs = random_refs(tmp_path)
    meta = meta_for(rs, BUDGET, False)
    g = meta_grid(meta)
    spec = GridSpec.build(g, "cpu")
    b = batch(rs, meta, np.random.default_rng(21), 3)
    A = allowed_mask(spec, b["cell_on"], BUDGET, False)
    x = uniform_sample(A, torch.Generator().manual_seed(10))
    tt = torch.rand(b["tt"].shape, generator=torch.Generator().manual_seed(11)) < 0.5
    gains, _ = rewire_gains(spec, x, b["cell_on"], tt)
    ch = GraphNet.gain_channels(spec, x, b["cell_on"], tt)
    R, S, n = tt.shape[-1], g.num_src, g.n
    for i in range(x.shape[0]):
        for cell in range(g.L * g.W):
            for slot in (0, 1):
                for node in range(S):
                    for pol in (0, 1):
                        want = gains[i, 2 * cell + slot, 2 * node + pol].item() / R
                        got = ch[i, 1 + n + cell, node, (2 * slot + pol) * 2].item()
                        assert abs(want - got) < 1e-6
        for node in range(S):
            for pol in (0, 1):
                want = gains[i, 2 * g.L * g.W, 2 * node + pol].item() / R
                assert abs(want - ch[i, S, node, pol * 2].item()) < 1e-6


def test_diagnosis_of_a_correct_circuit_flags_nothing_to_fix(tmp_path):
    rs = random_refs(tmp_path)
    meta = meta_for(rs, SHAPE, True)
    spec = GridSpec.build(meta_grid(meta), "cpu")
    b = batch(rs, meta, np.random.default_rng(15), 8)
    dg = diagnose(spec, b["x1"], b["cell_on"], b["tt"])
    assert not dg["fix"].any() and not dg["rect"].any()
    assert dg["obs"].any()


@pytest.mark.parametrize("feedback", ["wiring", "output", "nodes", "diagnosis", "gains"])
def test_feedback_starts_silent_then_depends_on_the_guess(tmp_path, feedback):
    rs = random_refs(tmp_path)
    meta = meta_for(rs, BUDGET, False)
    spec = GridSpec.build(meta_grid(meta), "cpu")
    net = tiny_net(meta, feedback)
    b = batch(rs, meta, np.random.default_rng(9), 4)
    A = allowed_mask(spec, b["cell_on"], BUDGET, False)
    x = uniform_sample(A, torch.Generator().manual_seed(1))
    guess = uniform_sample(A, torch.Generator().manual_seed(2))
    t = torch.full((x.shape[0],), 0.5)
    args = (spec, x, b["cell_on"], b["tt"], t, b["budget"])
    with torch.no_grad():
        assert torch.equal(net(*args), net(*args, guess=guess))    # zero-initialised
        for lin in (net.fb_h, net.fb_e, net.fb_y):
            torch.nn.init.normal_(lin.weight, std=0.5)
        with_guess, without = net(*args, guess=guess), net(*args)
        assert not torch.allclose(with_guess, without)
        off = net(*args, guess=guess, fb_on=torch.zeros(x.shape[0], dtype=torch.bool))
        assert torch.allclose(off, without)


def test_feedback_kinds_see_what_they_should(tmp_path):
    """The wiring control must not react to the simulated function of the guess; the output
    and per-signal kinds must, and only the per-signal kind sees the internal signals."""
    rs = random_refs(tmp_path)
    meta = meta_for(rs, BUDGET, False)
    spec = GridSpec.build(meta_grid(meta), "cpu")
    b = batch(rs, meta, np.random.default_rng(10), 4)
    A = allowed_mask(spec, b["cell_on"], BUDGET, False)
    guess = uniform_sample(A, torch.Generator().manual_seed(3))
    _, right_tt, _ = simulate(spec, guess, b["cell_on"])     # the guess is 0% wrong against this
    other_tt = ~right_tt                                     # and 100% wrong against this
    terms = {}
    for kind in ("wiring", "output", "nodes"):
        net = tiny_net(meta, kind)
        for lin in (net.fb_h, net.fb_e, net.fb_y):
            torch.nn.init.normal_(lin.weight, std=0.5)
        with torch.no_grad():
            terms[kind] = (net.feedback_terms(spec, guess, b["cell_on"], right_tt),
                           net.feedback_terms(spec, guess, b["cell_on"], other_tt))
    S = spec.grid.num_src
    (h1, e1, y1), (h2, e2, y2) = terms["wiring"]
    assert torch.equal(h1, h2) and torch.equal(e1, e2) and torch.equal(y1, y2)
    (h1, _, y1), (h2, _, y2) = terms["output"]
    assert not torch.equal(h1[:, S:], h2[:, S:]) and torch.equal(h1[:, :S], h2[:, :S])
    assert not torch.equal(y1, y2)
    wiring_h = terms["wiring"][0][0]
    nodes_h = terms["nodes"][0][0]
    cells = slice(1 + spec.grid.n, S)
    assert not torch.allclose(wiring_h[:, cells], nodes_h[:, cells])


def test_diagnosis_kind_starts_like_nodes_and_sees_more(tmp_path):
    rs = random_refs(tmp_path)
    meta = meta_for(rs, BUDGET, False)
    spec = GridSpec.build(meta_grid(meta), "cpu")
    nodes, diag = tiny_net(meta, "nodes"), tiny_net(meta, "diagnosis")
    state = diag.state_dict()
    for k, v in nodes.state_dict().items():
        assert torch.equal(v, state[k]), k
    b = batch(rs, meta, np.random.default_rng(16), 4)
    A = allowed_mask(spec, b["cell_on"], BUDGET, False)
    guess = uniform_sample(A, torch.Generator().manual_seed(6))
    for net in (nodes, diag):
        torch.manual_seed(1)
        for lin in (net.fb_h, net.fb_e, net.fb_y):
            torch.nn.init.normal_(lin.weight, std=0.5)
    with torch.no_grad():
        h_nodes = nodes.feedback_terms(spec, guess, b["cell_on"], b["tt"])[0]
        h_diag = diag.feedback_terms(spec, guess, b["cell_on"], b["tt"])[0]
    cells = slice(1 + spec.grid.n, spec.grid.num_src)
    assert not torch.allclose(h_nodes[:, cells], h_diag[:, cells])
    assert torch.allclose(h_nodes[:, :1 + spec.grid.n], h_diag[:, :1 + spec.grid.n])


def test_diagnosis_feedback_is_equivariant_to_cell_order(tmp_path):
    rs = random_refs(tmp_path)
    meta = meta_for(rs, BUDGET, False)
    g = meta_grid(meta)
    spec = GridSpec.build(g, "cpu")
    b = batch(rs, meta, np.random.default_rng(17), 2)
    A = allowed_mask(spec, b["cell_on"], BUDGET, False)
    guess = uniform_sample(A, torch.Generator().manual_seed(7))
    # swap the first two cells of the top layer: nothing may read them except the output
    W, top = g.W, g.L - 1
    c0, c1 = top * W, top * W + 1
    swapped = guess.clone()
    swapped[:, [2 * c0, 2 * c0 + 1, 2 * c1, 2 * c1 + 1]] = guess[:, [2 * c1, 2 * c1 + 1, 2 * c0, 2 * c0 + 1]]
    n0, n1 = 2 * (1 + g.n + c0), 2 * (1 + g.n + c1)
    out = swapped[:, 2 * g.L * W:]
    remap = out.clone()
    for a, z in ((n0, n1), (n1, n0)):
        for p in (0, 1):
            remap[out == a + p] = z + p
    swapped[:, 2 * g.L * W:] = remap
    d1, d2 = diagnose(spec, guess, b["cell_on"], b["tt"]), diagnose(spec, swapped, b["cell_on"], b["tt"])
    perm = list(range(g.L * W))
    perm[c0], perm[c1] = c1, c0
    for k in ("obs", "req", "fix", "brk", "rect"):
        assert torch.equal(d1[k][:, perm], d2[k]), k


@pytest.mark.parametrize("feedback", ["wiring", "output", "nodes", "diagnosis", "gains"])
def test_two_pass_training_step_and_equivariance(tmp_path, feedback):
    rs = random_refs(tmp_path)
    meta = meta_for(rs, SHAPE, True)
    spec = GridSpec.build(meta_grid(meta), "cpu")
    net = tiny_net(meta, feedback)
    net.train()
    b = batch(rs, meta, np.random.default_rng(11), 8)
    loss, info = step_loss(net, spec, meta, b, torch.device("cpu"), check_legal=True, p_fb=1.0)
    loss.backward()
    assert net.training and torch.isfinite(loss) and 0.0 <= info["fb_guess_exact"] <= 1.0
    assert net.fb_h.weight.grad is not None and net.fb_h.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("feedback", ["wiring", "nodes", "diagnosis", "gains"])
def test_feedback_sampling_legal_and_rollable(tmp_path, feedback):
    rs = random_refs(tmp_path)
    meta = meta_for(rs, BUDGET, False)
    g = meta_grid(meta)
    spec = GridSpec.build(g, "cpu")
    net = tiny_net(meta, feedback)
    b = batch(rs, meta, np.random.default_rng(12), 6)
    for roll in (0, 2):
        x = sample(net, spec, b["cell_on"], b["tt"], b["budget"], BUDGET, False, steps=3, roll_feedback=roll,
                   generator=torch.Generator().manual_seed(0))
        assert allowed_mask(spec, b["cell_on"], BUDGET, False).gather(2, x[:, :, None]).all()
