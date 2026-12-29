import numpy as np

from experiments.structure import continuous_cut as solver
from sewable.core import CubicBezier, Line, Panel, QuadBezier


def polygon(pts):
    v = np.array(pts, float)
    ends = [(i, (i + 1) % len(pts)) for i in range(len(pts))]
    return Panel("corner", v, ends, [Line(v[i], v[j]) for i, j in ends])


def test_jacobian():
    p = polygon([(0, 0), (50, 0), (55, 40), (0, 40)])
    p.edges[0] = CubicBezier(p.vertices[0], [1, 8], [40, -5], p.vertices[1])
    p.edges[1] = QuadBezier(p.vertices[1], [58, 20], p.vertices[2])
    x, ids, _ = solver.points(p)

    def f(v):
        return solver.equations(p, ids, range(4), v, list(range(len(x))))

    val, grad = f(x)
    np.testing.assert_allclose(val, 0, atol=1e-10)
    d = np.random.default_rng(282).normal(size=x.shape)
    num = (f(x + 1e-5 * d)[0] - f(x - 1e-5 * d)[0]) / 2e-5
    np.testing.assert_allclose(grad @ d.ravel(), num, atol=1e-7)
    assert solver.cut.hull(p, solver.rebuild(p, x, ids)) < 1e-12


def test_problem_corner():
    p = polygon([(0, 0), (60, 0), (30, 6), (24, 38), (0, 40)])
    assert set(solver.cut.flags(p)) == {("spike", 1, None)}
    q, v = solver.repair(p, p, {0, 1})
    assert q is not None, v
    assert not solver.cut.flags(q)
    assert solver.cut.hull(p, q) <= 10 + 1e-6
    for i in (0, 1):
        assert abs(p.edges[i].length() - q.edges[i].length()) < 1e-6


def test_intersection_pair():
    p = polygon([(0, 0), (55, 44), (0, 44), (55, 0)])
    assert solver.crossings(p) == [(0, 2)]
    q, _ = solver.repair(p, p, set())
    assert q is None
