import numpy as np
import pytest
from free_boundary_lengths import decode, free_edges, optimize, restore
from minimum_seam_radius import minimum
from solve_local_seam_graph import residual

from sewable.core.geometry import Arc, Line, QuadBezier
from sewable.core.pattern import Panel, Pattern, Stitch


def sample():
    parts = {}
    for name, w in (("a", 100.0), ("b", 130.0), ("c", 70.0)):
        v = np.array([[0.0, 0.0], [w, 0.0], [w, 60.0], [0.0, 60.0]])
        ends = [(i, (i + 1) % 4) for i in range(4)]
        parts[name] = Panel(name, v, ends, [Line(v[i], v[j]) for i, j in ends])
    stitches = [Stitch(("a", 0), ("b", 0)), Stitch(("a", 2), ("c", 0))]
    return Pattern("test", parts, stitches), [
        ["seam_equal", s.a, s.b] for s in stitches
    ]


def test_simultaneous_feasibility():
    p, ops = sample()
    a = optimize(p, ops, hard=True, turn=False)
    b = optimize(p, ops, hard=True, turn=True)
    assert a["radius"] == pytest.approx(minimum(p, ops)[0])
    assert a["radius"] == pytest.approx(13.5)
    assert b["radius"] == pytest.approx(6.75)
    assert all(residual(restore(p, b), op) <= 3.00001 for op in ops)
    assert all(residual(p, op) == 30 for op in ops)
    q, s = decode(p, ops, turn=True, interior=False)
    assert max(residual(q, op) for op in ops) <= 3
    np.testing.assert_array_equal(
        q.panels["a"].vertices, restore(p, **s).panels["a"].vertices
    )
    assert ("a", 2) not in free_edges(p)
    with pytest.raises(ValueError):
        optimize(p, [["seam_equal", ("a", 1), ("b", 0)]])


def test_preserve_curves_and_locked_stitches():
    p, ops = sample()
    p.panels["a"].edges[1] = QuadBezier([100, 0], [108, 30], [100, 60])
    p.panels["b"].edges[1] = Arc([130, 0], [130, 60], 52.0)
    assert ("a", 1) not in free_edges(p) and ("b", 1) not in free_edges(p)
    sol = optimize(p, ops)
    q = restore(p, sol)
    for code in ("a", "b", "c"):
        for i in range(4):
            e, f = p.edge((code, i)), q.edge((code, i))
            for t in np.linspace(0, 1, 51):
                assert abs(e.point(t) - f.point(t)).sum() <= 10.00001
    sol["panels"]["a"]["length"][0] = None
    with pytest.raises(ValueError):
        restore(p, sol)


def test_margin_only_for_nonplain():
    p, ops = sample()
    op = ["gather", ("b", 0), ("a", 0), 1.32]
    assert residual(p, op) < 3
    assert decode(p, [op], turn=False, interior=False)[0] is p
    q, step = decode(p, [op], turn=False, interior=True)
    assert residual(q, op) < 1e-6 and step["factor"] == 1
    assert (
        decode(p, ops, turn=True, interior=False)[1]
        == decode(p, ops, turn=True, interior=True)[1]
    )
