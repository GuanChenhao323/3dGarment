import numpy as np
import pytest
from bound_curve_spans import D4, TOL, distances, relax, sample

from sewable.core.geometry import Arc, CubicBezier, Line, QuadBezier


@pytest.mark.parametrize(
    "edge",
    [
        Line([0, 0], [3, 4]),
        QuadBezier([0, 0], [2, 70], [100, 5]),
        CubicBezier([1, 1], [30, 60], [10, 90], [32, 4]),
        Arc([0, 1], [10, 10], 22, True),
    ],
)
def test_interpolation_envelope(edge):
    poly = sample(edge)
    points = np.stack([edge.point(t) for t in np.linspace(0, 1, 201)])
    assert distances(poly, points).max() < TOL + 1e-10
    assert distances(poly, np.array([[-300.0, -300.0]])).min() > 100


def test_single_symmetry_for_all_seams():
    assert len(np.unique(D4, axis=0)) == 8
    cost = np.full((3, 3, 8, 4), 50.0)
    cost[0, 1, 0] = [1, 1, 50, 50]
    cost[0, 1, 1] = [50, 50, 1, 1]
    cost[1, 0, 0] = 1
    cost[2, 2, 0] = 1
    a = relax(cost, [0, 1, 2])
    assert all(
        (x < 5).sum(axis=1).max() == n
        for x, n in zip(a.values(), (0, 2, 2), strict=True)
    )
    cost[0, 1, 2] = 1
    assert (relax(cost, [0, 1, 2])["symmetric"] < 5).sum(axis=1).max() == 4
