import numpy as np
import pytest
from locked_edge_response import edit, freeze, generate, response, slide

from sewable.core.geometry import Line, QuadBezier
from sewable.core.pattern import Panel, Pattern, Stitch


def toy(curved=False):
    panels = {}
    for k in ("a", "b"):
        v = np.array([[0.0, 0.0], [100.0, 0.0], [100.0, 60.0], [0.0, 60.0]])
        e = [(i, (i + 1) % 4) for i in range(4)]
        edges = [Line(v[i], v[j]) for i, j in e]
        if curved:
            edges[0] = QuadBezier(v[0], [45, -12], v[1])
        panels[k] = Panel(k, v, e, edges)
    return Pattern("two", panels, [Stitch(("a", 0), ("b", 0))])


def test_directed_responses():
    a, b = ("a", 0), ("b", 0)
    for fixed, expected in ((a, 50), (b, 200)):
        assert response(["gather", a, b, 2.0], fixed, 100.0, 90.0) == expected
    for fixed, y, expected in (
        (a, 105, 100),
        (a, 96, 96),
        (a, 80, 100 / 1.1),
        (b, 112, 110),
        (b, 80, 100),
    ):
        assert response(["ease", a, b, 0.1], fixed, 100.0, y) == pytest.approx(expected)
    with pytest.raises(ValueError):
        response(["seam_equal", a, b], ("z", 0), 1.0, 1.0)


@pytest.mark.parametrize("curved", [False, True])
def test_both_directions_are_pinned(curved):
    p = toy(curved)
    a, b = ("a", 0), ("b", 0)
    lookup = ["seam_equal", a, b]
    model = ["ease", a, b, 0.1]
    z = generate(p, [lookup], [model])
    assert len(z["trials"]) == 1
    for j, request in enumerate(z["trials"][0]["edits"]):
        ref = (a, b)[j // 2]
        x = p.edge(ref).length() + (-6, 6)[j % 2]
        assert request["status"] == "hit"
        for name, res in request["results"].items():
            q = p.copy()
            for k, i, v in res["moves"]:
                q.panels[k].vertices[i] = v
                q.panels[k].sync_edges()
            assert q.edge(ref).length() == pytest.approx(x, abs=1e-5)
            if name in ("equal", "lookup", "ratio"):
                assert q.edge(a).length() == pytest.approx(q.edge(b).length(), abs=1e-5)
    assert not generate(p, [lookup], [lookup])["trials"]
    assert np.array_equal(p.panels["a"].vertices[:2], [[0.0, 0.0], [100.0, 0.0]])


def test_fixed_and_clipped():
    p = toy()
    a, b = ("a", 0), ("b", 0)
    assert edit(p, {a, ("a", 1)}, a, b, 6, {})["status"] == "fixed"
    assert slide(p, b, 200, freeze(p)) == "limited"
    assert p.edge(b).length() == pytest.approx(120)
