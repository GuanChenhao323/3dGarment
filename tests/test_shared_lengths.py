import numpy as np
import pytest
from shared_lengths import DIAGONALS, decode, materialize, solve_lengths, support
from solve_local_seam_graph import residual

from sewable.core.geometry import Arc, CubicBezier, Line, QuadBezier
from sewable.core.pattern import Panel, Pattern


def panel(name, w, shape="line"):
    v = np.array([[0.0, 0.0], [w, 0.0], [w, 100.0], [0.0, 100.0]])
    ep = [(j, (j + 1) % 4) for j in range(4)]
    edges = [Line(v[i], v[j]) for i, j in ep]
    if shape == "quad":
        edges[0] = QuadBezier(v[0], [w / 2, -15], v[1])
    if shape == "cubic":
        edges[0] = CubicBezier(v[0], [w / 3, -12], [2 * w / 3, -9], v[1])
    if shape == "arc":
        edges[0] = Arc(v[0], v[1], w * 0.81, False, "left")
    return Panel(name, v, ep, edges)


@pytest.mark.parametrize("shape", ["line", "quad", "cubic", "arc"])
def test_curve_budget_and_replay(shape):
    p = Pattern(
        "pair", {"a": panel("a", 120.0, shape), "b": panel("b", 95.0, shape)}, []
    )
    op = ["seam_equal", ["a", 0], ["b", 0]]
    q, data = decode(p, [op])
    assert data["factor"] == 1 and residual(q, op) <= 3
    r = materialize(p, **data)
    assert p.panels["a"].vertices[1, 0] == 120
    for name in p.panels:
        np.testing.assert_array_equal(r.panels[name].vertices, q.panels[name].vertices)
        assert q.panels[name].is_loop()
        for i in range(4):
            x, y = p.edge((name, i)), q.edge((name, i))
            assert y.length() == pytest.approx(
                x.length() + data["solution"][name]["length"][i]
            )
            for t in np.linspace(0, 1, 31):
                assert abs(x.point(t) - y.point(t)).sum() <= 10.00001


@pytest.mark.parametrize("side", ["right", "left"])
@pytest.mark.parametrize("large", [True, False])
def test_support(side, large):
    arc = Arc([25.0, 18.0], [-24.0, 53.0], 40.0, large, side)
    x = (
        np.array([arc.point(t) - arc.pts[0] for t in np.linspace(0, 1, 2001)])
        @ DIAGONALS.T
    )
    lo, hi = support(arc)
    assert (x >= lo - 1e-7).all() and (x <= hi + 1e-7).all()
    np.testing.assert_allclose([lo, hi], [x.min(0), x.max(0)], atol=1e-4)


@pytest.mark.parametrize(
    ("kind", "r", "w"),
    [("gather", 1.5, 168.0), ("ease", 0.1, 137.0), ("ease", 0.05, 86.0)],
)
def test_directed(kind, r, w):
    p = Pattern("pair", {"a": panel("a", w), "b": panel("b", 100.0)}, [])
    op = [kind, ["a", 0], ["b", 0], r]
    q, _ = decode(p, [op])
    assert residual(p, op) > 3 and residual(q, op) <= 3
    assert solve_lengths(p, [op], 0) == {}
    assert solve_lengths(q, [op]) == {}


def test_preserve_pass_and_reject_corruption():
    p = Pattern(
        "triplet",
        {"a": panel("a", 160.0), "b": panel("b", 100.0), "c": panel("c", 160.0)},
        [],
    )
    op = ["seam_equal", ["a", 0], ["b", 0]]
    good = ["seam_equal", ["a", 2], ["c", 2]]
    q, data = decode(p, [op, good])
    assert 3 < residual(q, op) < residual(p, op) and residual(q, good) <= 3
    data["solution"]["a"]["length"][0] += 1.0
    with pytest.raises(ValueError):
        materialize(p, **data)
    with pytest.raises(ValueError):
        solve_lengths(p, [op], -1.0)
