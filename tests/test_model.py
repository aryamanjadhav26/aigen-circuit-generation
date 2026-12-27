"""G0 gate for E-base: legality of teacher-forced targets, sampler bookkeeping (an oracle
policy must rebuild the reference exactly), validity/depth of random circuits,
equivariance of the network, and a short learning smoke test."""
import os
import random

import numpy as np
import pytest
import torch

from aigen import abc
from aigen.aig import AIG
from aigen.data.store import save_refs
from aigen.eval.evaluate import score_circuit, shuffled_targets, npn_signature
from aigen.model.net import EBaseNet, NetConfig
from aigen.model.sampler import generate, random_policy
from aigen.model.state import LAYER, TOPO, State, best_literal_errors, legal_pairs, pair_index, simulate
from aigen.model.train import data_meta, gate_loss, train
from aigen.model.train_data import collate, load_refset, make_example, batch_to_state


def random_refs(tmp_path, n=4, count=60, seed=0):
    """Small reference file built with ABC (or random AIGs when ABC is absent)."""
    rng = random.Random(seed)
    tts = []
    while len(tts) < count:
        t = rng.getrandbits(1 << n)
        if t not in (0, (1 << (1 << n)) - 1):
            tts.append([t])
    if abc.have_abc():
        aigs = abc.synthesize(tts, n, "size")
    else:
        pytest.skip("ABC not built")
    keep = [i for i, a in enumerate(aigs) if a.num_gates > 0]
    path = str(tmp_path / "refs.npz")
    save_refs(path, n, [tts[i] for i in keep], [aigs[i] for i in keep], keep)
    return load_refset(path, cache=False)


@pytest.mark.parametrize("mode", [LAYER, TOPO])
def test_teacher_forcing_targets_are_legal(tmp_path, mode):
    rs = random_refs(tmp_path)
    rng = np.random.default_rng(0)
    for _ in range(5):
        ex = [make_example(rs, int(i), rng, mode, augment=True) for i in rng.integers(0, len(rs), 64)]
        b = collate(ex, rs.n)
        st = batch_to_state(b, rs.n, torch.device("cpu"))
        legal = legal_pairs(st, mode)
        ti = pair_index(b["tgt"][:, 0], b["tgt"][:, 1], st.N)
        assert legal.view(st.B, -1).gather(1, ti[:, None]).all()


def test_npn_augmentation_preserves_function(tmp_path):
    rs = random_refs(tmp_path)
    rng = np.random.default_rng(1)
    from aigen.model.train_data import apply_npn, random_npn
    for i in range(len(rs)):
        g = int(rs.num_gates[i])
        gates, outs, tt = apply_npn(rs.gates[i, :g], rs.outs[i], rs.tt[i], rs.n, *random_npn(rs.n, rs.m, rng))
        a = AIG(rs.n, [tuple(x) for x in gates.tolist()], outs.tolist())
        assert a.simulate() == [int("".join(map(str, row[::-1])), 2) for row in tt]


def oracle_policy(rs, w_max):
    """Puts all mass on the lowest-index remaining reference gate of the current layer.
    The sampler passes only still-active rows, so rows are identified by their target."""
    by_tt = {rs.tt[i].tobytes(): i for i in range(len(rs))}

    def pol(st: State, cols):
        N = cols.shape[1]
        pl = torch.full((st.B, 2 * N, 2 * N), -1e4)
        sl = torch.full((st.B, w_max), -1e4)
        for b in range(st.B):
            i = by_tt[st.tt[b].numpy().astype(np.uint8).tobytes()]
            g = int(rs.num_gates[i])
            lay = rs.layer[i, :g]
            l = int(st.cur_layer[b])
            sl[b, int((lay == l).sum()) - 1] = 0
            k = int(np.flatnonzero(lay < l).size + st.cur_count[b])
            a, c = rs.gates[i, k]
            pl[b, min(a, c), max(a, c)] = pl[b, max(a, c), min(a, c)] = 0
        return pl, sl
    return pol


def test_oracle_policy_rebuilds_reference(tmp_path):
    rs = random_refs(tmp_path)
    meta = data_meta(rs)
    rows = list(range(len(rs)))
    tt = torch.from_numpy(rs.tt).bool()
    g = generate(oracle_policy(rs, meta["w_max"]), tt, rs.n, LAYER, meta["L_cap"], meta["w_max"],
                 meta["g_cap"], temperature=0)
    for b, i in enumerate(rows):
        tts = [int("".join(map(str, row[::-1])), 2) for row in rs.tt[i]]
        ex, wrong, size, depth = score_circuit(rs.n, g.gates[b], int(g.ngates[b]), g.outputs[b], tts)
        assert ex and g.attached[b].all() and not g.truncated[b]
        assert size == rs.num_gates[i] and depth == rs.depth[i]


@pytest.mark.parametrize("mode", [LAYER, TOPO])
def test_random_policy_circuits_valid_and_depth_bounded(mode):
    n, B = 5, 64
    tt = torch.randint(0, 2, (B, 1, 1 << n)).bool()
    L_cap, w_max, g_cap = 4, 5, 20
    g = generate(random_policy(w_max), tt, n, mode, L_cap, w_max, g_cap,
                 generator=torch.Generator().manual_seed(0))
    for b in range(B):
        a = AIG(n, [tuple(int(x) for x in r) for r in g.gates[b, :g.ngates[b]]], [int(o) for o in g.outputs[b]])
        a.check_valid()
        if mode == LAYER:
            assert a.depth() <= L_cap
        assert g.ngates[b] <= g_cap


def test_network_is_equivariant_to_same_layer_gate_swap():
    torch.manual_seed(0)
    n = 3
    net = EBaseNet(NetConfig(n=n, m=1, d=32, heads=4, layers=2, ff=64, dk=16, w_max=4, max_layer=6)).eval()
    # gates 0,1 in layer 1 (nodes 4,5); gate 2 in layer 2 uses both
    gates = torch.tensor([[[2, 4], [3, 7], [8, 11]]])
    swapped = torch.tensor([[[3, 7], [2, 4], [10, 9]]])          # swap nodes 4<->5, remap gate 2
    mk = lambda g: State(n, g, torch.tensor([[1, 1, 2]]), torch.ones(1, 3, dtype=torch.bool),  # noqa: E731
                         torch.randint(0, 2, (1, 1, 8), generator=torch.Generator().manual_seed(1)).bool(),
                         torch.tensor([3]), torch.tensor([0]))
    s1, z1 = net(mk(gates))
    s2, z2 = net(mk(swapped))
    perm = torch.arange(1 + n + 3)
    perm[4], perm[5] = 5, 4
    lp = torch.stack([2 * perm, 2 * perm + 1], 1).reshape(-1)
    assert torch.allclose(s1, s2[:, lp][:, :, lp], atol=1e-4)
    assert torch.allclose(z1, z2, atol=1e-5)


def test_best_literal_errors():
    n = 3
    from aigen.aig import pi_tables
    t = pi_tables(n)[1] ^ 0b1                                   # x1 with one row flipped
    bits = torch.tensor([[[(t >> r) & 1 for r in range(8)]]]).bool()
    assert best_literal_errors(bits, n).item() == 1


def test_shuffled_targets_derangement():
    rng = np.random.default_rng(0)
    tt = rng.integers(0, 2, (50, 1, 16)).astype(np.uint8)
    s = shuffled_targets(tt, 4, seed=0)
    pi = s["pi"]
    assert sorted(pi.tolist()) == list(range(50))
    assert all(pi[i] != i and npn_signature(tt[pi[i]], 4) != npn_signature(tt[i], 4) for i in range(50))


def test_learning_smoke(tmp_path):
    """A tiny model overfits a handful of functions quickly on CPU (loss must fall)."""
    rs = random_refs(tmp_path, count=8).subset(np.arange(4))
    cfg = dict(mode=LAYER, steps=150, batch_size=32, lr=2e-3, warmup=10, seed=0, augment=False,
               ckpt_every=1000, log_every=50, num_workers=0,
               net=dict(d=64, heads=4, layers=2, ff=128, dk=32))
    hist = []
    path = train(cfg, rs, str(tmp_path / "run"), torch.device("cpu"), log=lambda s: hist.append(s))
    ck = torch.load(path, weights_only=False)
    losses = [h["loss"] for h in ck["history"] if "loss" in h]
    assert losses[-1] < 0.5 * losses[0]


# ---------------------------------------------------------------- R1 / diagnostics
from aigen.model.net import pair_features, phi_dim  # noqa: E402
from aigen.model.state import literal_columns  # noqa: E402
from aigen.eval.probe import last_gate_probe  # noqa: E402


def test_pair_features_match_brute_force():
    g = torch.Generator().manual_seed(0)
    B, N, R = 2, 6, 16
    cols = torch.randint(0, 2, (B, N, R), generator=g).bool()
    cols[:, 3] = cols[:, 1]                                   # a duplicate node
    tt = torch.randint(0, 2, (B, 1, R), generator=g).bool()
    lit = literal_columns(cols)
    valid = torch.ones(B, 2 * N, dtype=torch.bool)
    valid[1, 10:] = False                                     # last nodes of example 1 absent
    f = pair_features(lit, tt, valid)
    assert f.shape[-1] == phi_dim(1)
    for b in range(B):
        T = tt[b, 0]
        existing = {tuple(lit[b, k].tolist()) for k in range(2 * N) if valid[b, k]}
        for i in range(2 * N):
            for j in range(2 * N):
                c = lit[b, i] & lit[b, j]
                cov = (c & T).sum() / max(T.sum(), 1)
                assert abs(f[b, i, j, 0] - cov) < 1e-6
                assert f[b, i, j, 5] == float(torch.equal(c, T))
                assert f[b, i, j, 6] == float(torch.equal(c, ~T))
                assert f[b, i, j, 7] == float(not (c & ~T).any())
                new = tuple(c.tolist()) not in existing and tuple((~c).tolist()) not in existing
                assert f[b, i, j, -1] == float(new), (b, i, j)


def test_probe_with_oracle_and_random(tmp_path):
    rs = random_refs(tmp_path)
    by = {}

    def oracle(st, cols):
        N = cols.shape[1]
        pl = torch.zeros(st.B, 2 * N, 2 * N)
        for b in range(st.B):
            k = int(torch.nonzero(~st.gate_valid[b])[0])
            a, c = st.gates[b, k].tolist()
            pl[b, a, c] = pl[b, c, a] = 10
        return pl, torch.zeros(st.B, 4)
    r = last_gate_probe(oracle, rs, LAYER, torch.device("cpu"))
    assert r["tables"] > 10 and r["top1"] == 1.0 and r["ref_hit"] == 1.0
    u = last_gate_probe(random_policy(4), rs, LAYER, torch.device("cpu"))
    assert 0 < u["chance"] < 0.5


@pytest.mark.parametrize("phi", ["true", "ctrl"])
def test_phi_network_equivariant_and_trains(tmp_path, phi):
    torch.manual_seed(0)
    n = 3
    net = EBaseNet(NetConfig(n=n, m=1, d=32, heads=4, layers=2, ff=64, dk=16, w_max=4, max_layer=6, phi=phi)).eval()
    gates = torch.tensor([[[2, 4], [3, 7], [8, 11]]])
    swapped = torch.tensor([[[3, 7], [2, 4], [10, 9]]])
    mk = lambda g: State(n, g, torch.tensor([[1, 1, 2]]), torch.ones(1, 3, dtype=torch.bool),  # noqa: E731
                         torch.randint(0, 2, (1, 1, 8), generator=torch.Generator().manual_seed(1)).bool(),
                         torch.tensor([3]), torch.tensor([0]))
    s1, _ = net(mk(gates))
    s2, _ = net(mk(swapped))
    perm = torch.arange(1 + n + 3)
    perm[4], perm[5] = 5, 4
    lp = torch.stack([2 * perm, 2 * perm + 1], 1).reshape(-1)
    assert torch.allclose(s1, s2[:, lp][:, :, lp], atol=1e-4)
    rs = random_refs(tmp_path, count=8).subset(np.arange(4))
    cfg = dict(mode=LAYER, steps=60, batch_size=16, lr=2e-3, warmup=5, seed=0, augment=True, ckpt_every=1000,
               log_every=30, num_workers=0, net=dict(d=32, heads=4, layers=2, ff=64, dk=16, phi=phi))
    path = train(cfg, rs, str(tmp_path / f"run_{phi}"), torch.device("cpu"), log=lambda s: None)
    h = [x for x in torch.load(path, weights_only=False)["history"] if "loss" in x][-1]
    assert {"gate_set_acc", "gate_ce_floor", "gate_acc_ceiling"} <= set(h)
    assert h["gate_set_acc"] >= h["gate_acc"] - 1e-9
