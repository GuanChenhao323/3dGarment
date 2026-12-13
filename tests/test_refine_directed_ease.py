import numpy as np
from refine_directed_ease import refine, residual

from sewable.core.geometry import Line
from sewable.core.pattern import Panel, Pattern


def panel(name, w):
    v = np.array([[0.0, 0.0], [w, 0.0], [w, 60.0], [0.0, 60.0]])
    ends = [(i, (i + 1) % 4) for i in range(4)]
    return Panel(name, v, ends, [Line(v[a], v[b]) for a, b in ends])


def test_small_excess():
    p = Pattern("two", {"a": panel("a", 110), "b": panel("b", 100)}, [])
    op = ["ease", ("a", 0), ("b", 0), 0.08]
    assert 1 < residual(p, op) < 3
    assert refine(p, p, [["seam_equal", *op[1:3]]]) is p
    q = refine(p, p, [op])
    assert residual(q, op) <= 1 and residual(p, op) > 1
    assert refine(p, q, [op]) is q


def test_budget_already_exhausted():
    p = Pattern("two", {"a": panel("a", 170), "b": panel("b", 60)}, [])
    op = ["ease", ("a", 0), ("b", 0), 0.04]
    q = p.copy()
    for name, sgn in [("a", 1), ("b", -1)]:
        v = q.panels[name]
        v.vertices[:2, 0] += [sgn * 10.0, -sgn * 10.0]
        v.sync_edges()
    assert refine(p, q, [op]) is q
