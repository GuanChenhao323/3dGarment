import numpy as np
import pytest

from experiments.structure import flexible_controls as solver
from sewable.core.geometry import CubicBezier, QuadBezier
from tests.test_free_boundary_lengths import sample


@pytest.mark.parametrize("flex", [True, False])
def test_reference_free_motion(flex):
    p, ops = sample()
    ans = solver.attempt(p, ops, flex, solver.failures(p))
    assert ans["status"] == "accepted"
    q = solver.apply(p, ans["steps"][-1]["motion"])
    assert all(solver.residual(q, op) <= 3 for op in ops)
    assert all(solver.residual(p, op) == 30 for op in ops)


@pytest.mark.parametrize("cubic", [True, False])
def test_bezier_bound_and_binding(cubic):
    p, ops = sample()
    panel = p.panels["a"]
    x, y = panel.vertices[:2]
    edge = (
        CubicBezier(x, [22.0, -20.0], [77.0, -12.0], y)
        if cubic
        else QuadBezier(x, [50.0, -25.0], y)
    )
    panel.edges[0] = edge
    for flex in (True, False):
        m = solver.propose(p, ops, flex, p)
        assert m
        q = solver.apply(p, m)
        f = q.edge(("a", 0))
        assert (
            max(abs(f.point(t) - edge.point(t)).sum() for t in np.linspace(0, 1, 101))
            <= 10.00001
        )
        if not flex:
            motion = {k: b.vertices - p.panels[k].vertices for k, b in q.panels.items()}
            assert np.allclose(
                f.pts, solver.turn.transform(p, motion).edge(("a", 0)).pts
            )
        m[-1] = [5.0, 5.1]
        with pytest.raises(ValueError):
            solver.apply(p, m)


def test_control_only_motion():
    p, _ = sample()
    panel = p.panels["a"]
    panel.edges[0] = QuadBezier(panel.vertices[0], [50.0, 30.0], panel.vertices[1])
    v, c = solver.indices(p)
    m = np.zeros((len(v) + len(c), 2))
    m[c["a", 0, 1], 1] = 8.0
    q = solver.apply(p, m)
    assert np.allclose(q.panels["a"].vertices, panel.vertices)
    assert q.edge(("a", 0)).length() > panel.edges[0].length()
