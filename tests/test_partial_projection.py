import numpy as np
import pytest

from experiments.structure import partial_projection as m
from sewable.core.geometry import Line
from sewable.core.pattern import Panel, Pattern


def test_transitive_and_stationary():
    s = [{1}, {2}, {1, 2}, {3}, set(), {4}]
    assert m.component(s, {5}, {0, 1, 3, 5}) == {3}
    assert m.component(s, {5}, {0, 1, 2, 3, 5}) == {1, 2, 3}


def test_no_good_rows_and_cost():
    c = {"x": 8, "y": 2, "z": 3}
    bad = [{"x": 0, "y": 0}, {"y": 1, "z": 0}]
    assert m.minimum(c, bad) == {"y", "z"}
    assert not m.minimum(c, [])
    with pytest.raises(RuntimeError):
        m.minimum(c, [{"x": 0}, {"x": 1}])


def fixture():
    panels = {}
    for name, w in zip("abcd", (100, 108, 100, 150), strict=True):
        v = np.array([[0.0, 0.0], [w, 0.0], [w, 100.0], [0.0, 100.0]])
        e = [(0, 1), (1, 2), (2, 3), (3, 0)]
        panels[name] = Panel(name, v, e, [Line(v[i], v[j]) for i, j in e])
    from sewable.core.pattern import Stitch

    p = Pattern("trial", panels, [Stitch((a, 0), (b, 0)) for a, b in ("ab", "cd")])
    q = p.copy()
    for k in "ac":
        q.panels[k].vertices[1, 0] += 7
        q.panels[k].sync_edges()
    return p, q, [["seam_equal", [a, 0], [b, 0]] for a, b in ("ab", "cd")]


def test_mixed_and_veto(monkeypatch):
    p, q, ops = fixture()
    r = m.select(p, q, ops)
    for k in m.MODES:
        assert r[k]["selected"] == [("a", 1)] and r[k]["bad"] == [1]
        assert r[k]["choice"] == "mixed"
    monkeypatch.setattr(m, "veto", lambda *_: "T1")
    r = m.select(p, q, ops)
    assert r["minimum"]["choice"] == "raw" and r["minimum"]["bad"] == [0, 1]
    assert m.select(p, q, ops[:1])["component"]["choice"] == "projected"


def test_failed_neighbor():
    p, q, ops = fixture()
    ops[1][1] = ["a", 1]
    r = m.select(p, q, ops)
    assert r["component"]["choice"] == "raw"
    assert r["minimum"]["selected"] == [("a", 1)]
    assert p.panels["a"].vertices[1, 0] == 100
