import numpy as np
import pytest
from audit_alterations import counts, propose
from shorten_one_edge import intersections, shorten

from sewable.core.geometry import Arc, CubicBezier, Line, QuadBezier
from sewable.core.pattern import Panel, Pattern


def square(size=100, top=None):
    v = np.array([[0.0, 0.0], [size, 0.0], [size, size], [0.0, size]])
    t = [(i, (i + 1) % 4) for i in range(4)]

    def panel(name):
        e = [Line(v[a], v[b]) for a, b in t]
        if top and name == "a":
            e[0] = top
        return Panel(name, v.copy(), t, e)

    return Pattern("test", {n: panel(n) for n in ("a", "b")}, [])


@pytest.mark.parametrize(
    "edge",
    [
        None,
        QuadBezier([0, 0], [50, -20], [100, 0]),
        CubicBezier([0, 0], [20, -10], [65, -20], [100, 0]),
        Arc([0, 0], [100, 0], 70),
    ],
)
def test_linkage(edge):
    p = square(top=edge)
    q, step = shorten(p, ("a", 0), ("b", 1))
    assert step["status"] == "ok"
    assert q.panels["b"] is p.panels["b"]
    for k, e in enumerate(p.panels["a"].edges):
        new = q.edge(("a", k))
        assert new.length() == pytest.approx(e.length() * (0.95 if not k else 1))
        for t in np.linspace(0, 1, 65):
            assert np.linalg.norm(new.point(t) - e.point(t)) <= step["motion"] + 1e-7
    assert (
        np.count_nonzero(
            np.linalg.norm(p.panels["a"].vertices - q.panels["a"].vertices, axis=1)
        )
        == 1
    )


def test_blocked():
    p = square(300)
    assert shorten(p, ("a", 0), ("b", 0))[1]["status"] == "linkage"
    assert shorten(p, ("a", 0), ("a", 1))[1]["status"] == "same_panel"
    assert not list(intersections(np.zeros(2), np.ones(2), 0.1, 0.2))


def test_decision():
    p = square()
    a, b = ["a", 0], ["b", 0]
    r = {"original": [["seam_equal", a, b]], "program": [["ease", a, b, 0.06]]}
    x, y = [z for z, q in propose(p, r)]
    assert x["accept"] == {"original": 0, "program": 0, "always": 1}
    assert y["accept"] == {"original": 0, "program": 1, "always": 1}
    for i, z in enumerate((x, y)):
        z.update(feasible=i, t2=1)
        z["accept"]["reference"] = i
    rows = [x, y, {"status": "linkage"}]
    assert counts(rows, "original")["missed"] == 1
    assert counts(rows, "program")["retained"] == 1
    assert counts(rows, "always")["unsafe"] == 1
