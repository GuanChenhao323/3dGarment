import numpy as np
import pytest

from experiments.structure.vector_seam_location import (
    STAGES,
    choose,
    first,
    graph,
    peak,
    tables,
)


def test_cycles_and_flip():
    a = graph.port_system(
        {"a": [0, 1], "b": [0, 1]}, [(("a", i), ("b", i), 1) for i in range(2)]
    )
    p, m, v = choose(a, a, lambda u, w: float(u != w), lambda u, w: float(u[1] == w[1]))
    assert v == 0 and p == {"a": "a", "b": "b"} and m["a", 0] == ("a", 1)
    b = graph.port_system(
        {"x": [0, 1], "y": [0, 1]}, [(("x", i), ("y", i), 0) for i in range(2)]
    )
    with pytest.raises(ValueError):
        choose(a, b, lambda u, w: 0, lambda u, w: 0)


def test_assignment_and_outline_only():
    a = graph.port_system(
        {"a": [0, 1], "b": [0, 1], "c": [0]}, [((k, 0), (k, 1), 0) for k in "ab"]
    )
    p, _, v = choose(a, a, lambda u, w: float(u == w), lambda u, w: 1.0)
    assert p == {"a": "b", "b": "a", "c": "c"} and v == 3.0


def test_endpoint_metric():
    x = np.array([[0.0, 0.0], [4.0, 0.0], [6.0, 8.0]])
    u, v = ("p", 0), ("q", 1)
    assert peak([(u, v)], (None, {u: x}), (None, {v: x[::-1]})) == 10.0


def test_first_loss():
    clean = dict.fromkeys(STAGES, 1)
    assert first(clean) == "pass"
    assert first({**clean, "length": 0, "local10": 0}) == "length"
    with pytest.raises(ValueError):
        tables([])
