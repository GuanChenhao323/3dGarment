import numpy as np
import pytest
from minimum_seam_radius import isolated, minimum

from sewable.core.geometry import Line
from sewable.core.pattern import Panel, Pattern


def sample(widths):
    panels = {}
    for k, w in widths.items():
        v = np.array([[0.0, 0.0], [w, 0.0], [w, 40.0], [0.0, 40.0]])
        ends = [(i, (i + 1) % 4) for i in range(4)]
        panels[k] = Panel(k, v, ends, [Line(v[a], v[b]) for a, b in ends])
    return Pattern("test", panels, [])


def test_isolated_radius():
    p = sample({"a": 100.0, "b": 150.0})
    ops = [["seam_equal", ["a", 0], ["b", 0]]]
    r, _ = minimum(p, ops)
    assert r == pytest.approx(47 / 4)
    assert isolated(p, ops) == [[0], [0]]
    assert isolated(p, ops, r) == [[], []]


def test_shared_closure_gap():
    p = sample({"a": 100.0, "b": 130.0, "c": 70.0})
    ops = [["seam_equal", ["a", 0], ["b", 0]], ["seam_equal", ["a", 2], ["c", 0]]]
    assert isolated(p, ops) == [[], []]
    assert minimum(p, ops)[0] == pytest.approx(13.5)


@pytest.mark.parametrize("kind,r,w", [("gather", 1.5, 150.0), ("ease", 0.2, 116.0)])
def test_zero_shift(kind, r, w):
    p = sample({"a": w, "b": 100.0})
    assert minimum(p, [[kind, ["a", 0], ["b", 0], r]])[0] == pytest.approx(0)
