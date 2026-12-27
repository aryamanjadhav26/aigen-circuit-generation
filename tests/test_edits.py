"""Edit-shaped corruption: every edit is legal, reports exactly the variables it changed, and has the
structural effect it claims."""
import numpy as np
import pytest
import torch

from aigen.graph.debug_loop import Circuit, run_loop
from aigen.graph.edits import APPLY, EDITS, State, corrupt_edits
from aigen.graph.grid import FULL, GridSpec, allowed_mask, uniform_sample
from aigen.layered import Grid, decode


def legal_of(grid):
    spec = GridSpec.build(grid, "cpu")
    on = torch.ones(1, grid.L, grid.W, dtype=torch.bool)
    return allowed_mask(spec, on, FULL, False)[0].numpy()


def random_state(grid, seed):
    spec = GridSpec.build(grid, "cpu")
    on = torch.ones(1, grid.L, grid.W, dtype=torch.bool)
    gen = torch.Generator().manual_seed(seed)
    return uniform_sample(allowed_mask(spec, on, FULL, False), gen)[0].numpy().astype(np.int64)


GRIDS = [Grid(4, 1, 6, 5), Grid(6, 1, 8, 8)]


@pytest.mark.parametrize("grid", GRIDS)
@pytest.mark.parametrize("kind", EDITS)
def test_edit_is_legal_and_reports_its_changes(grid, kind):
    legal = legal_of(grid)
    rng = np.random.default_rng(0)
    applied = 0
    for seed in range(25):
        x = random_state(grid, seed)
        s = State(grid, x)
        res = APPLY[kind](s, rng)
        if res is None:
            continue
        applied += 1
        y, touched = res
        assert legal[np.arange(len(y)), y].all()
        changed = np.flatnonzero(y != x)
        assert set(changed.tolist()) <= set(touched.tolist())
        assert decode(y, grid).depth() <= grid.L
    assert applied >= 10


def test_bypass_frees_the_gate_and_insert_uses_a_free_cell():
    grid = GRIDS[1]
    rng = np.random.default_rng(1)
    for seed in range(20):
        x = random_state(grid, seed)
        s = State(grid, x)
        res = APPLY["bypass"](s, rng)
        if res is None:
            assert not s.live.any()
            continue
        y, touched = res
        assert State(grid, y).live.sum() < s.live.sum()
        res = APPLY["insert"](s, rng)
        if res is not None:
            y, touched = res
            f = int(touched[0]) // 2
            assert not s.live[f] and State(grid, y).live[f]


def test_cone_delete_frees_the_cone():
    grid = GRIDS[1]
    rng = np.random.default_rng(2)
    for seed in range(20):
        x = random_state(grid, seed)
        s = State(grid, x)
        res = APPLY["cone_delete"](s, rng)
        if res is None:
            continue
        y, rd = res
        node = int(x[rd[0]]) >> 1
        c = s.node_cell(node)
        cone = s.mffc(c)
        after = State(grid, y).live
        assert not (after & cone).any()


def test_window_rewires_only_its_group():
    grid = GRIDS[1]
    rng = np.random.default_rng(3)
    for seed in range(20):
        x = random_state(grid, seed)
        s = State(grid, x)
        res = APPLY["window"](s, rng)
        if res is None:
            continue
        y, touched = res
        cells = set((touched // 2).tolist())
        assert len(cells) <= 6 and all(s.live[c] for c in cells)
        assert (y[2 * grid.L * grid.W] == x[2 * grid.L * grid.W])


def test_corrupt_edits_then_loop_repairs():
    grid = GRIDS[1]
    rng = np.random.default_rng(4)
    for seed in range(5):
        x = random_state(grid, seed)
        tt = Circuit(grid, x, 0).out
        y, touched, applied = corrupt_edits(grid, x, 3, EDITS, rng)
        assert len(applied) <= 3
        c = Circuit(grid, y, int(tt))
        trace = []
        res = run_loop(c, "oracle", "oracle", 30, 40, rng, trace=trace)
        assert res.violations == 0 and len(trace) == res.steps
        if res.exact:
            assert decode(c.x, grid).simulate()[0] == int(tt)
