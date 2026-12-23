import numpy as np
from screen_panel_edits import resize

from experiments.structure import pinned_resize as pr
from sewable.core.geometry import Line
from sewable.core.pattern import Panel, Pattern, Stitch


def example():
    p = {}
    for name in ("a", "b"):
        v = np.array([[0.0, 0.0], [200.0, 0.0], [200.0, 50.0], [0.0, 50.0]])
        ep = [(j, (j + 1) % 4) for j in range(4)]
        p[name] = Panel(name, v, ep, [Line(v[i], v[j]) for i, j in ep])
    pat = Pattern("two", p, [Stitch(("a", 0), ("b", 0))])
    ops = pr.programs(
        pat, [["ease", ["a", 0], ["b", 0], 0.1]], [["seam_equal", ["a", 0], ["b", 0]]]
    )
    return pat, ops


def test_exact_pin_and_release():
    p, ops = example()
    q = resize(p, "a", 0, 1)
    for m, policy in ops.items():
        r = pr.propagate(p, q, "a", policy)
        assert np.array_equal(q.panels["a"].vertices, r.panels["a"].vertices)
        assert not pr.excess(r, policy).any()
        moved = np.abs(r.panels["b"].vertices - p.panels["b"].vertices)
        assert moved.sum(1).max() <= 10.000001
        assert (moved.max() == 0) == (m in ("release", "emitted"))
    assert p.panels["a"].edges[0].length() == 200


def test_sign_matters():
    p, ops = example()
    q = resize(p, "a", 0, -1)
    assert pr.excess(q, ops["release"]).any()
    assert not pr.excess(q, ops["reverse"]).any()


def test_ordered_gather():
    assert pr.branches(["gather", None, None, 2]) == ((0.5, -1), (-0.5, 1))
    assert pr.branches(["ease", None, None, 0.25]) == ((0.8, -1), (-1, 1))
