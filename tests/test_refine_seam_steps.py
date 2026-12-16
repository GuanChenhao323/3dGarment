import numpy as np
import pytest
from refine_seam_steps import direction, frozen, interval, minimum_gap, refine
from solve_local_seam_graph import endpoint_step, residual

from sewable.core.geometry import Arc, Line, QuadBezier
from sewable.core.pattern import Panel, Pattern


def sample(a=220.0, b=200.0):
    def panel(k, n):
        v = np.array([[0.0, 0.0], [n, 0.0], [n, 50.0], [0.0, 50.0]])
        ends = [(i, (i + 1) % 4) for i in range(4)]
        return Panel(k, v, ends, [Line(v[i], v[j]) for i, j in ends])

    return Pattern("test", {"a": panel("a", a), "b": panel("b", b)}, [])


OP = ["gather", ["a", 0], ["b", 0], 1.0]


def test_step_and_no_refill():
    p = sample(300.0)
    q, t = refine(p, [OP])
    assert minimum_gap(p, OP) == pytest.approx(60.0)
    assert residual(q, OP) == pytest.approx(60.0)
    assert t[-1]["max_path"] <= 10.00001
    assert (
        direction(
            q, [OP], {(n, i): 10.0 for n in ["a", "b"] for i in range(2)}, set(), True
        )
        == {}
    )
    assert residual(p, OP) == 100


def test_fixed_arc_controls_and_tangent():
    p = sample()
    a = p.panels["a"]
    v = a.vertices
    a.edges[0] = QuadBezier(v[0], [120.0, 56.0], v[1])
    a.edges[1] = Arc(v[1], v[2], 60.0)
    fixed = frozen(p)
    assert fixed == {("a", 1), ("a", 2)}
    lo, hi = interval(p, ["a", 0], fixed)
    for dx in np.linspace(-10.0, 10.0, 41):
        q = p.copy()
        q.panels["a"].vertices[0] += np.array([dx, 10 - abs(dx)])
        q.panels["a"].sync_edges()
        assert lo - 1e-7 <= q.edge(("a", 0)).length() <= hi + 1e-7
    q, t = refine(p, [OP])
    assert t
    assert np.array_equal(a.vertices[1:3], q.panels["a"].vertices[1:3])
    assert np.array_equal(a.edges[0].pts[1], q.panels["a"].edges[0].pts[1])


def test_unchanged_first_lp_and_protected_neighbor():
    p = sample()
    ops = [OP, ["ease", ["a", 1], ["b", 1], 0.1]]
    assert refine(p, [ops[1]]) == (p, [])
    step = direction(p, ops, {}, frozen(p), False)
    old = endpoint_step(p, ops)
    assert step.keys() == old.keys()
    for k in old:
        np.testing.assert_allclose(step[k], old[k])
    q, trace = refine(p, ops, ring=True)
    assert residual(q, OP) <= 3 and residual(q, ops[1]) <= 3
    assert all(t["max_path"] <= 10.00001 for t in trace)


def test_ease_reverse_bound_is_unscaled_and_does_not_force_cap():
    from bound_free_seams import floor_gap

    ease = ["ease", ["a", 0], ["b", 0], 0.1]
    gather = ["gather", ["a", 0], ["b", 0], 1.1]
    assert floor_gap(ease, (95, 96), (100, 103)) == 4
    assert floor_gap(ease, (100, 101), (100, 100)) == 0
    assert floor_gap(gather, (100, 101), (100, 100)) > 8
    assert floor_gap(ease, (120, 135), (95, 100)) == pytest.approx(120 / 1.1 - 100)
    assert floor_gap(["seam_equal"], (105, 110), (92, 101)) == 4
