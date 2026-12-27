"""Core contracts: simulation, AIGER I/O, NPN transforms, ABC agreement, layered grid."""
import itertools
import random

import numpy as np
import pytest

from aigen import abc
from aigen.aig import AIG, full_mask, pi_tables, transform_npn
from aigen.layered import Grid, decode, encode, levelize
from aigen.truth import npn_canonical_all, npn_transform

needs_abc = pytest.mark.skipif(not abc.have_abc(), reason="ABC binary not built")


def random_aig(n, m, g, rng):
    a = AIG(n)
    for _ in range(g):
        hi = 2 * (n + 1 + a.num_gates)
        a.add_and(rng.randrange(2, hi), rng.randrange(2, hi))
    a.outputs = [rng.randrange(0, 2 * (n + 1 + a.num_gates)) for _ in range(m)]
    return a


def brute_eval(a: AIG, row: int):
    vals = [0] + [(row >> i) & 1 for i in range(a.n)]
    for x, y in a.gates:
        vals.append((vals[x >> 1] ^ (x & 1)) & (vals[y >> 1] ^ (y & 1)))
    return [vals[o >> 1] ^ (o & 1) for o in a.outputs]


def test_simulation_matches_row_by_row():
    rng = random.Random(0)
    for n in (1, 3, 6, 8):
        a = random_aig(n, 2, 30, rng)
        tts = a.simulate()
        for r in range(1 << n):
            assert [(t >> r) & 1 for t in tts] == brute_eval(a, r)


def test_pi_convention():
    assert pi_tables(2) == [0b1010, 0b1100]


@pytest.mark.parametrize("fmt", ["aag", "aig"])
def test_aiger_roundtrip(tmp_path, fmt):
    rng = random.Random(1)
    a = random_aig(5, 2, 40, rng)
    p = tmp_path / f"c.{fmt}"
    a.write(str(p))
    b = AIG.read(str(p))
    assert b.simulate() == a.simulate() and b.num_gates == a.num_gates


def test_prune_and_depth():
    a = AIG(2)
    x = a.add_and(2, 4)
    a.add_and(3, 5)            # dead
    y = a.add_and(x, 3)
    a.outputs = [y ^ 1]
    assert a.size() == 2 and a.depth() == 2
    p = a.prune()
    assert p.num_gates == 2 and p.simulate() == a.simulate()


def test_npn_transform_circuit_vs_table():
    rng = random.Random(2)
    n = 4
    for _ in range(50):
        a = random_aig(n, 1, 12, rng)
        perm = list(range(n))
        rng.shuffle(perm)
        s, o = rng.randrange(1 << n), rng.randrange(2)
        b = transform_npn(a, perm, s, [o])
        assert b.simulate()[0] == npn_transform(a.simulate()[0], n, perm, s, o)
        assert b.size() == a.size() and b.depth() == a.depth()


def test_npn_class_count():
    # Known: 4 classes for n=1? (0, x, and complements merge) -> 2 ; n=2 -> 4 ; n=3 -> 14 ; n=4 -> 222
    for n, k in ((2, 4), (3, 14)):
        assert len(np.unique(npn_canonical_all(n))) == k


@needs_abc
def test_abc_synthesis_and_cec_agree_with_simulator():
    rng = random.Random(3)
    n = 5
    tables = [[rng.getrandbits(1 << n)] for _ in range(20)]
    aigs = abc.synthesize(tables, n, "size")     # synthesize() itself asserts simulation == table
    for a, t in zip(aigs, tables):
        assert abc.cec(a, t)
        assert not abc.cec(a, [t[0] ^ 1])
        st = abc.abc_print_stats(a)
        assert st["and"] == a.size() and st["lev"] == a.depth()


@needs_abc
def test_abc_multi_output():
    rng = random.Random(4)
    n = 6
    t = [rng.getrandbits(64), rng.getrandbits(64)]
    a = abc.synthesize([t], n, "delay")[0]
    assert a.simulate() == t and abc.cec(a, t)


def test_layered_roundtrip_and_depth_bound():
    rng = random.Random(5)
    nrng = np.random.default_rng(0)
    for _ in range(100):
        a = random_aig(4, 1, 15, rng).prune()
        if a.num_gates == 0:
            continue
        lev = levelize(a)
        L = max(lev) + rng.randrange(0, 3)
        W = max(np.bincount(lev))
        g = Grid(4, 1, L, W)
        for placement in ("asap", "alap"):
            x = encode(a, g, nrng, placement=placement)
            assert x is not None
            b = decode(x, g)
            assert b.simulate() == a.simulate()
            assert b.num_gates == a.num_gates and b.depth() <= L
            A = g.allowed()
            assert A[np.arange(g.num_vars), x].all(), "encoded reference must be legal"


def test_any_legal_assignment_decodes_within_budget():
    g = Grid(3, 2, 4, 3)
    A = g.allowed()
    rng = np.random.default_rng(1)
    for _ in range(200):
        x = np.array([rng.choice(np.flatnonzero(A[v])) for v in range(g.num_vars)])
        a = decode(x, g)
        a.check_valid()
        assert a.depth() <= g.L
