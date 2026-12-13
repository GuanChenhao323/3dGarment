import pytest
from anonymous_pattern import CLOSE, END, FREE, NEXT, OPEN
from score_anonymous_beam import shape
from score_panel_boundaries import evaluate


def test_pair_allowed():
    p = [OPEN, FREE, FREE, NEXT]
    t = [*p, CLOSE, FREE, FREE, END]
    g = shape(t)
    d = {"starts": [[p, -1.0]], "pairs": [[t, -1.0]]}
    v = evaluate(g, d)
    assert v["best"] == 1
    d["pairs"] = []
    assert evaluate(g, d)["first"] == 1
    d["starts"] = []
    assert evaluate(g, d)["first"] == 0
    d["pairs"] = [[t, -1.0]]
    with pytest.raises(ValueError):
        evaluate(g, d)
