from experiments.structure.conditional_amount_coverage import (
    classify,
    collect,
    decision,
)


def test_independent_selection():
    vals = [({"a": 1.2, "b": 2.0}, 1.2, 100.0), ({"a": 1.2, "b": 2.0}, 2.0, 100.0)]
    v = collect(("a", "b"), vals)
    assert (v["source"], v["exact"], v["interval"]) == (0, 1, 1)
    vals.append(({"a": 1.2, "b": 2.0}, 1.5, 100.0))
    w = collect(("a", "b"), vals)
    assert (w["exact"], w["interval"], w["missed"]) == (0, 1, 1)


def test_boundaries():
    assert classify([1.25, 1.75], 1.5, 18.0) == ([1, 1], 0, 0)
    assert classify([1.25, 1.75], 1.5, 19.0) == ([0, 0], 0, 0)
    assert classify([1.25], 1.5, 19.0) == ([0], 0, 1)
    assert classify([1.75], 1.5, 19.0) == ([0], 1, 0)
    assert classify([1.1], 2.0, 0.0) == ([1], 0, 0)


def test_policy():
    a = {"exact": 10, "interval": 10}
    b = {"exact": 6, "interval": 7}
    assert decision(a, a)["select"] == 1
    assert decision(a, b)["interpolate"] == 1
    assert decision(b, b)["new"] == 1
