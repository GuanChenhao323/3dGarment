import numpy as np

from experiments.structure.sewn_run_slide import limits, move, offset, runs
from sewable.core.geometry import Line, QuadBezier
from sewable.core.pattern import Panel


def test_wrap_and_closed():
    c = [0, 1, 2, 3, 4, 5]
    assert runs(c, {5, 0, 1, 3}) == [([3], 2, 4), ([5, 0, 1], 4, 2)]
    assert runs(c, set(c)) == [(c, None, None)]
    assert runs(c, set()) == []


def test_motion():
    e = np.array([[10.0, 20.0], [20.0, 10.0]])
    u = np.array([1.0, 0.0])
    assert np.allclose(offset(e, u, "slide"), [10.0, 0.0])
    assert np.allclose(offset(e, u, "translate"), [5.0, 5.0])
    assert np.allclose(offset(e, u * 0, "slide"), [0.0, 0.0])


def test_shared_vertex():
    x = np.array([[0.0, 0.0], [30.0, 0.0], [30.0, 50.0], [0.0, 50.0]])
    edges = [
        QuadBezier(x[0], [10.0, 4.0], x[1]),
        Line(x[1], x[2]),
        Line(x[2], x[3]),
        Line(x[3], x[0]),
    ]
    p = Panel("a", x, [(0, 1), (1, 2), (2, 3), (3, 0)], edges)
    before = [e.length() for e in edges]
    move(p, [0, 1], np.array([3.0, 2.0]))
    assert np.allclose(p.vertices[1], [33.0, 2.0])
    assert np.allclose(p.edges[0].pts[1], [13.0, 6.0])
    assert np.allclose([e.length() for e in p.edges[:2]], before[:2])


def test_bound_with_arbitrary_recentering():
    rng = np.random.default_rng(43)
    for _ in range(80):
        seq = [rng.normal(size=(n, 2)) * 60 for n in (2, 6, 4)]
        low, budget = limits(seq)
        shifted = [v + rng.uniform(-5, 5, size=2) for v in seq]
        x = np.vstack(shifted)
        assert low <= budget <= np.sum((x - x.mean(0)) ** 2) + 1e-6
