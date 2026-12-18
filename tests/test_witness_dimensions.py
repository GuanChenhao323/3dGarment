import numpy as np
from witness_dimensions import hybrids, perimeter, ratios, scaled

from sewable.core.geometry import Arc, Line, QuadBezier
from sewable.core.pattern import Panel, Pattern


def example(name):
    v = np.array([[0.0, 0.0], [30.0, 0.0], [30.0, 40.0]])
    return Panel(
        name,
        v,
        [(0, 1), (1, 2), (2, 0)],
        [Arc(v[0], v[1], 40.0), QuadBezier(v[1], [34.0, 17.0], v[2]), Line(v[2], v[0])],
    )


def test_scale_curves():
    p = example("a")
    q = scaled(p, 1.2, "b")
    assert q.name == "b" and q.edges[0].radius == 48.0 and p.edges[0].radius == 40.0
    np.testing.assert_allclose(
        [e.length() for e in q.edges], [1.2 * e.length() for e in p.edges]
    )
    np.testing.assert_allclose(scaled(q, 1 / 1.2, "c").vertices, p.vertices)


def test_order_and_shape():
    a = np.array([2.0, 3.0, 1.0])
    b = np.array([5.0, 5.0, 6.0])
    r = ratios(a, b)
    np.testing.assert_allclose(a * r["order"], [1.0, 2.0, 3.0])
    np.testing.assert_allclose(a * r["size"], b)
    np.testing.assert_allclose(b * r["shape"], a)
    np.testing.assert_allclose(np.roll(r["size"], 1), r["shift"])
    t = example("x")
    t.edges[1] = Line(t.vertices[1], t.vertices[2])
    p = Pattern("p", {"a": example("a")}, [])
    gt = Pattern("t", {"x": t}, [])
    q = dict(hybrids(p, gt, {"a": "x"}))
    np.testing.assert_allclose(
        perimeter(q["shape"].panels["a"]), perimeter(p.panels["a"])
    )
    assert isinstance(q["shape"].panels["a"].edges[1], Line)
    assert isinstance(q["size"].panels["a"].edges[1], QuadBezier)
