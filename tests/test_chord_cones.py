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


def test_distinct_design_denominator_and_fallback():
    from audit_gather_chords import union

    def candidate(old, passed, distance):
        return {
            "complete": 1,
            "predicted": 0,
            "excluded": 1 - old,
            "old": {"verified": old},
            "blocks": {"10": [], "40": []},
            "new": {"verified": passed},
            "motion": distance,
        }

    a = candidate(1, 1, 5)
    b = candidate(0, 1, 15)
    c = candidate(1, 0, 5)
    m = {"complete": 0}
    cases = [
        {"arms": {"geometry": u, "program": v}}
        for u, v in ((a, a), (c, a), (b, b), (c, m), (m, m))
    ]
    low = union(cases, 10)
    high = union(cases, 40)
    assert low["n"] == 5 and low["any_complete"] == 4 and low["both_complete"] == 3
    assert low["old"] == 3 and low["verified"] == 2 and low["loss"] == 1
    assert high["gain"] == 1 and high["loss"] == 1 and high["verified"] == 3


def test_triangle_inequality_relaxation_contains_changing_directions():
    from solve_chord_cones import intervals, scaffold

    p = pattern(200, 100)
    op = ["gather", ["a", 0], ["b", 0], 2.5]
    assert intervals(scaffold(p)[1], [op], 1)
    assert not intervals(scaffold(p)[1], [op], 10)
    assert solve(p, [op], 10)[0] is not None
