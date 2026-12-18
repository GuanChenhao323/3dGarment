"""Independent checks on the new construction and its two motion budgets."""

import numpy as np
import pytest
from free_boundary_lengths import restore
from guard_cut_geometry import failures
from reserve_motion import first_step, predict, split_panel
from run_free_boundary import attempt
from score_coupled_images import displacement

from sewable.core.geometry import Line, QuadBezier
from sewable.core.pattern import Panel, Pattern, Stitch


def panel(name, w):
    v = np.array([[0.0, 0.0], [w, 0.0], [w, 50.0], [0.0, 50.0]])
    ends = [(i, (i + 1) % 4) for i in range(4)]
    return Panel(name, v, ends, [Line(v[i], v[j]) for i, j in ends])


def test_hull_pressure():
    p = panel("x", 100.0)
    p.edges[0] = QuadBezier(
        np.array([0.0, 0.0]), np.array([50.0, -100.0]), np.array([100.0, 0.0])
    )
    dl = 0.1 * p.edges[0].length()
    data = {
        "shift": [[0.0, 0.0], [10.0, 0.0], [10.0, 0.0], [0.0, 0.0]],
        "length": [dl, None, None, None],
    }
    a, r = split_panel(p, data)
    assert r == pytest.approx(15.0)
    assert a["length"][0] == pytest.approx(dl / 3)
    assert a["shift"][1][0] == pytest.approx(10.0 / 3)


def test_motion_stages():
    p = Pattern(
        "x",
        {k: panel(k, w) for k, w in (("a", 100.0), ("b", 180.0), ("c", 60.0))},
        [Stitch(("a", 0), ("b", 0))],
    )
    ops = [["seam_equal", ("a", 0), ("b", 0)]]
    prior = attempt(p, ops, True, False)
    r = predict(p, ops, prior, failures(p))
    assert r["direct"] == r["staged"] == "accepted"
    field, s = first_step(p, r["trial"])
    assert s["c"] == 0
    early = restore(p, field)
    final = restore(early, **r["late"]["step"])
    assert 0 < displacement(p, early) <= 20.00001
    assert displacement(early, final) <= 10.00001
    assert displacement(p, final) <= 30.00001


def test_identity():
    p = Pattern(
        "x", {k: panel(k, 100.0) for k in ("a", "b")}, [Stitch(("a", 0), ("b", 0))]
    )
    ops = [["seam_equal", ("a", 0), ("b", 0)]]
    prior = attempt(p, ops, True, False)
    assert predict(p, ops, prior, failures(p)) == {
        "bad": 0,
        "direct": "satisfied",
        "staged": "satisfied",
    }
