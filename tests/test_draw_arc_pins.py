import numpy as np
import pytest

from experiments.structure.draw_arc_pins import edit, retry, slide
from sewable.core.geometry import Arc, Line
from sewable.core.pattern import Panel, Pattern


def ring():
    v = np.array([[0.0, 0.0], [80.0, 0.0], [80.0, 50.0], [0.0, 50.0]])
    pairs = [(i, (i + 1) % 4) for i in range(4)]
    edges = [
        Arc(v[i], v[j], 55.0, large_arc=i == 3) if i % 2 else Line(v[i], v[j])
        for i, j in pairs
    ]
    return Pattern("test", {"r": Panel("r", v, pairs, edges)}, [])


def test_release_straight_between_arcs():
    p = ring()
    a, b = ("r", 0), ("r", 2)
    assert edit.edit(p, edit.freeze(p), a, b, 6.0, {})["status"] == "fixed"
    result = retry(p, a, b, 6.0, {})
    assert result["status"] == "hit"
    assert len(result["results"]["equal"]["moves"]) == 4
    q = p.copy()
    assert slide(p, q, a, 86.0, set()) == "hit"
    for k in [1, 3]:
        x, y = p.edge(("r", k)), q.edge(("r", k))
        assert y.radius > x.radius
        assert y.length() / y.chord() == pytest.approx(x.length() / x.chord())


@pytest.mark.parametrize("j", [1, 3])
def test_direct_arc_change_clamp_and_lock(j):
    p = ring()
    a = ("r", j)
    s = p.edge(a).length()
    q = p.copy()
    assert slide(p, q, a, s - 6.0, {a}) == "hit"
    assert q.edge(a).length() == pytest.approx(s - 6.0)
    assert np.array_equal(q.panels["r"].vertices[j], p.panels["r"].vertices[j])
    assert slide(p, p.copy(), a, s + 300.0, set()) == "limited"
