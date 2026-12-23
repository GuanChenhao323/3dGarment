import pytest

from experiments.structure.free_intervals import inspect, intervals


def test_wrapped_and_single_and_isolated():
    rings = {"x": [3, 0, 1, 2], "y": [0, 1, 2], "z": [0, 1]}
    ports = {("x", 1), ("x", 3), ("y", 1)}
    spans, n = intervals(rings, ports, {(k, i): 1 for k in rings for i in rings[k]})
    assert n == 1
    assert spans == {("x", 3): (1, 1), ("x", 1): (1, 1), ("y", 1): (2, 2)}


def test_gap_after_matching_port():
    a = {1: (0, 0), 2: (2, 5)}
    b = {1: (1, 3), 2: (0, 0)}
    assert inspect(a, b, {1: 2, 2: 1})["category"] == "subdivision"
    r = inspect(a, b, {1: 1, 2: 2})
    assert r["category"] == "position"
    assert r["counts"] == {"extra": 1, "missing": 1, "short": 1}
    with pytest.raises(ValueError):
        inspect(a, b, {1: 1, 2: 1})
