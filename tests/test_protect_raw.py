import numpy as np
import pytest

from experiments.structure import protect_raw as m
from sewable.core.geometry import Line
from sewable.core.pattern import Panel, Pattern, Stitch


def shapes():
    panels = {}
    for k, w in zip("abcd", (100, 108, 100, 150), strict=True):
        a = np.array([[0.0, 0.0], [w, 0.0], [w, 100.0], [0.0, 100.0]])
        s = [(0, 1), (1, 2), (2, 3), (3, 0)]
        panels[k] = Panel(k, a, s, [Line(a[i], a[j]) for i, j in s])
    p = Pattern("trial", panels, [Stitch((k, 0), (j, 0)) for k, j in ("ab", "cd")])
    z = p.copy()
    for k, d in (("a", 7), ("b", 2), ("c", 8)):
        z.panels[k].vertices[1, 0] += d
        z.panels[k].sync_edges()
    ops = [["seam_equal", [i, 0], [j, 0]] for i, j in ("ab", "cd")]
    aux = [["gather", ["b", 0], ["a", 0], 1.1], ops[1]]
    return p, z, ops, aux


def test_minimum_undo():
    x = m.choose(*shapes())
    assert x["trigger"] and x["alerts"] == [0]
    assert x["least"]["removed"] == [("a", 1)]
    assert x["least"]["rollback"] == 7 and x["group"]["rollback"] == 9
    assert ("c", 1) in x["group"]["keep"]


def test_own_or_no_warning():
    p, z, a, b = shapes()
    assert not m.choose(p, z, a[:1], b[:1])["trigger"]
    assert not m.choose(p, z, a, a)["trigger"]
    with pytest.raises(ValueError):
        m.choose(p, z, a, b[::-1])


def test_restore_after_cut(monkeypatch):
    monkeypatch.setattr(m.proj, "veto", lambda *_: "T1")
    x = m.choose(*shapes())
    assert x["least"]["keep"] == [] and x["group"]["rollback"] == 17
