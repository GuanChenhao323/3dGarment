import numpy as np
import pytest

from experiments.structure import independent_controls as c
from sewable.core.geometry import Arc, CubicBezier, QuadBezier
from tests.test_free_boundary_lengths import sample


def curved():
    p, ops = sample()
    a = p.panels["a"]
    a.edges[0] = QuadBezier(a.vertices[0], [50.0, -20.0], a.vertices[1])
    a.edges[2] = CubicBezier(a.vertices[2], [80.0, 125.0], [20.0, 125.0], a.vertices[3])
    return p, ops


def test_independent_control_motion():
    p, _ = curved()
    _, paths, n = c.layout(p)
    u = np.zeros((n, 2))
    j = paths["a", 0][1]
    u[j] = [0, -9.0]
    with pytest.raises(ValueError, match="detachment"):
        c.transform(p, u, False)
    q = c.transform(p, u, True)
    for t in np.linspace(0, 1, 51):
        assert abs(q.edge(("a", 0)).point(t) - p.edge(("a", 0)).point(t)).sum() <= 10.0
    u[j] = [2, -9.0]
    with pytest.raises(ValueError, match="budget"):
        c.transform(p, u, True)


@pytest.mark.parametrize("flex", [True, False])
def test_solve_and_replay(flex):
    p, ops = sample()
    trial = c.candidate(p, ops, flex, c.failures(p))
    assert trial["status"] == "accepted"
    q = c.transform(p, trial["steps"][-1]["motion"], flex)
    assert max(c.residual(q, o) for o in ops) <= 3.0
    assert max(c.residual(p, o) for o in ops) == 30


def test_tangent_on_curves():
    p, ops = curved()
    for flex in (True, False):
        u = c.step(p, ops, flex, p)
        q = c.transform(p, u, flex)
        assert np.isfinite([e.length() for e in q.panels["a"].edges]).all()
        if not flex:
            for j in (0, 2):
                a, b = p.edge(("a", j)), q.edge(("a", j))
                assert a.length() / a.chord() == pytest.approx(b.length() / b.chord())


def test_arc_translation_only():
    p, _ = sample()
    panel = p.panels["a"]
    panel.edges[0] = Arc(panel.vertices[0], panel.vertices[1], 100.0)
    _, paths, n = c.layout(p)
    u = np.zeros((n, 2))
    u[paths["a", 0][0], 0] = 1
    with pytest.raises(ValueError, match="frozen"):
        c.transform(p, u, True)
