import numpy as np
import pytest
from solve_chord_cones import intervals, radii, scaffold, solve
from solve_local_seam_graph import residual

from sewable.core.geometry import Arc, Line, QuadBezier
from sewable.core.pattern import Panel, Pattern


def pattern(a, b):
    items = {}
    for k, n in (("a", a), ("b", b)):
        v = np.array([[0.0, 0.0], [n, 0.0], [n, 30.0], [0.0, 30.0]])
        ends = [(i, (i + 1) % 4) for i in range(4)]
        items[k] = Panel(k, v, ends, [Line(v[i], v[j]) for i, j in ends])
    return Pattern("sample", items, [])


def test_exact_extrema():
    assert radii([15, 0], 10) == (0, 35)
    assert radii([30, 20], 10)[0] == pytest.approx(15 * np.sqrt(2))
    assert radii([30, 4], 10)[0] == pytest.approx(np.hypot(10, 4))
    for v in ([5, 25], [-40, 10], [60, -60], [12, 14]):
        lo, hi = radii(v, 10)
        for x in range(-20, 21):
            for y in range(abs(x) - 20, 21 - abs(x)):
                assert lo - 1e-8 <= np.linalg.norm(np.array(v) + [x, y]) <= hi + 1e-8


@pytest.mark.parametrize(
    "kind,ratio,a,b,expected",
    [
        ("seam_equal", None, 200, 100, "receiver"),
        ("ease", 0.2, 100, 200, "donor"),
        ("gather", 2, 200, 200, "donor"),
    ],
)
def test_directions_and_budget(kind, ratio, a, b, expected):
    p = pattern(a, b)
    op = [kind, ["a", 0], ["b", 0]] + ([] if ratio is None else [ratio])
    assert intervals(scaffold(p)[1], [op], 10)[0]["short"] == expected
    assert solve(p, [op], 10)[0] is None
    q, state, d, _ = solve(p, [op])
    assert state == "ok" and d > 10 and residual(q, op) <= 3
    assert not intervals(scaffold(p)[1], [op], d + 1e-6)
    assert p.edge(("a", 0)).length() == a


def test_closed_panel_shared_vertices():
    p = pattern(130, 80)
    a = p.panels["a"]
    a.edges[0] = QuadBezier(a.vertices[0], [65.0, -15.0], a.vertices[1])
    a.edges[1] = Arc(a.vertices[1], a.vertices[2], 28)
    ops = [["seam_equal", ["a", j], ["b", j]] for j in (0, 1)]
    q, status, d, _ = solve(p, ops)
    assert status == "ok" and 0 < d < 20
    assert all(residual(q, t) <= 3 for t in ops)
    for panel in q.panels.values():
        for (i, j), e in zip(panel.endpoints, panel.edges, strict=True):
            assert np.array_equal(e.start, panel.vertices[i])
            assert np.array_equal(e.end, panel.vertices[j])
    assert solve(q, ops)[1] == "raw"
