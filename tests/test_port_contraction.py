import pytest

from experiments.structure import port_contraction as c


def test_intervals_and_shared_panel():
    # A and B start 8 mm apart. C is unrelated. Minimum change is 5 mm.
    rows = [("a", "b", 108.0, 100.0, -5.0, 2.0, 1.0, 1.0, 3.0)]
    for shared in (False, True):
        z = c.factors(["a", "b", "c"], [5.0, 4.0, 1.0], rows, shared)
        if shared:
            assert list(z.values()) == pytest.approx([5 / 7] * 3)
        else:
            assert z == pytest.approx({"a": 1.0, "b": 0.0, "c": 0.0})
    assert c.factors(["a"], [2], [("a", "a", 110, 100, -6, 3, 1, 1, 1)], False)[
        "a"
    ] == pytest.approx(1.0)
    assert c.factors(["a"], [2], [("a", "a", 110, 100, -6, 3, 1, 1, 0)], False) is None


def test_direction_and_rotation():
    rows = [("a", "b", 220, 100, -20, 0, 0.5, 0.5, 2)]
    assert c.factors(["a", "b"], [1, 1], rows, False)["a"] == pytest.approx(0.8)
    step = {
        "factor": 0.5,
        "solution": {
            "turn": True,
            "radius": 10.0,
            "panels": {"a": {"shift": [[6, 2]], "length": [None, -4]}},
        },
    }
    moved = c.apply(step, {"a": 0.25})
    assert moved["solution"]["panels"]["a"] == {
        "shift": [[1.5, 0.5]],
        "length": [None, -1],
    }
    assert step["solution"]["panels"]["a"]["length"][1] == -4
