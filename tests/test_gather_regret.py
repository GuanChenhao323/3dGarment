import numpy as np
import pytest
from free_boundary_lengths import optimize as old
from free_boundary_lengths import restore
from gather_regret import GRID, decode, optimize, planes
from solve_local_seam_graph import residual

from tests.test_free_boundary_lengths import sample


def test_exact_facets_at_knots_and_between():
    rng = np.random.default_rng(9)
    for z in (rng.random(len(GRID)), np.ones(len(GRID)), np.eye(len(GRID))[93]):
        p = z / z.sum()
        m = GRID[np.searchsorted(p.cumsum(), 0.5)]
        for centered in (True, False):
            a = planes(p, m, centered)
            for d in (0.0, 100.0, 373.4):
                for b in (0.0, 22.0, d * m, d * GRID[5], d * 1.2):
                    loss = p @ np.abs(GRID * d - b)
                    if centered:
                        loss -= d * (p @ np.abs(GRID - m))
                    assert (a @ [d, b]).max() == pytest.approx(loss, abs=1e-9)
    with pytest.raises(ValueError):
        planes(p, GRID[-1], True)


def test_median_and_deterministic_law():
    p, t = sample()
    w = np.eye(len(GRID))[165]
    ops = [["gather", ("b", 0), ("a", 0), 1 / GRID[165]], t[1]]
    original = old(p, ops, turn=True, interior=True)
    assert optimize(p, ops, [w, None], "median") == original
    q = restore(p, original)
    for mode in ("expected", "regret"):
        r, step = decode(p, ops, [w, None], mode)
        assert step["factor"] == 1.0
        for op in ops:
            assert residual(r, op) == pytest.approx(residual(q, op), abs=1e-6)
