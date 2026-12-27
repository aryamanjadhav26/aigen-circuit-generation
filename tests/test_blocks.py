"""Blocks with exact specifications (aigen/blocks.py) and the E099 / E100 reference builder."""
import os
import random
import sys

from aigen.aig import AIG
from aigen.blocks import assemble, block_refs, block_tables, library_split, raw_size, restrict_top
from aigen.eval.constructions import shannon_aig

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))


def rand_table(n, rng):
    return rng.getrandbits(1 << n)


def test_block_tables_are_cofactors():
    rng = random.Random(0)
    for n, k in ((6, 5), (7, 5), (8, 5), (6, 4)):
        t = rand_table(n, rng)
        bl = block_tables(t, n, k)
        assert len(bl) == 1 << (n - k)
        for r in range(1 << n):
            j, rl = r >> k, r & ((1 << k) - 1)
            assert (t >> r) & 1 == (bl[j] >> rl) & 1


def test_restrict_top_computes_the_cofactor():
    rng = random.Random(1)
    for _ in range(20):
        t = rand_table(6, rng)
        ref = shannon_aig(t, 6, (0, 2, 1, 3, 5, 4))          # an order that does not start at x5
        for j, (blk, spec) in enumerate(zip(block_refs(ref, 5), block_tables(t, 6, 5))):
            assert blk.n == 5 and blk.simulate() == [spec]
            assert blk.num_gates <= ref.num_gates
    a = AIG(2)
    a.outputs = [a.add_and(2, 4)]                              # x0 & x1
    assert restrict_top(a, [0]).num_gates == 0 and restrict_top(a, [0]).simulate() == [0]
    assert restrict_top(a, [1]).simulate() == [0b10]           # x0 over one input


def test_assemble_is_exact_and_shares():
    rng = random.Random(2)
    for n in (6, 7, 8):
        t = rand_table(n, rng)
        blocks = [shannon_aig(s, 5, (4, 3, 2, 1, 0)) for s in block_tables(t, n, 5)]
        a = assemble(n, 5, blocks)
        assert a.simulate() == [t]
        assert a.num_gates <= raw_size(n, 5, blocks)
    t = rand_table(5, rng)
    same = shannon_aig(t, 5, (4, 3, 2, 1, 0))
    a = assemble(6, 5, [same, same])                           # equal blocks: the mux disappears
    assert a.num_gates == same.num_gates and a.simulate()[0] == t | (t << 32)


def test_library_split_with_a_stand_in_library():
    rng = random.Random(3)
    leaf = lambda g, lib: shannon_aig(g, 4, (3, 2, 1, 0))    # noqa: E731
    for n in (6, 8):
        t = rand_table(n, rng)
        assert library_split(t, n, None, leaf).simulate() == [t]


def test_prepare_block_refs_work():
    from prepare_block_refs import _work
    rng = random.Random(4)
    rows = []
    for fid in range(5):
        t = rand_table(6, rng)
        ref = shannon_aig(t, 6, (1, 0, 3, 2, 5, 4))
        rows.append((fid, t, ref.gates, ref.outputs))
    for recipe, order in (("restrict", None), ("shannon", [4, 3, 2, 1, 0])):
        out = _work((recipe, order, rows))
        assert len(out) == 10
        for i, (f2, spec, gates, outs) in enumerate(out):
            fid, j = i // 2, i % 2
            assert f2 == 2 * fid + j and spec == block_tables(rows[fid][1], 6, 5)[j]
            assert AIG(5, gates, outs).simulate() == [spec]
