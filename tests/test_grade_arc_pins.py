import numpy as np
import pytest

from experiments.structure.grade_arc_pins import assess, restore, src
from sewable.core.geometry import Arc, Line
from sewable.core.pattern import Panel, Pattern


def example():
    v = np.array([[0.0, 0.0], [80.0, 0.0], [80.0, 50.0], [0.0, 50.0]])
    pairs = [(i, (i + 1) % 4) for i in range(4)]
    edges = [Arc(v[i], v[j], 100.0) if i % 2 else Line(v[i], v[j]) for i, j in pairs]
    return Pattern("test", {"r": Panel("r", v, pairs, edges)}, [])


def test_arc_replay_checks_address_and_propagation():
    p = example()
    a, b = ("r", 1), ("r", 3)
    op = ["seam_equal", a, b]
    z = src.retry(p, a, b, 6.0, {"attached": op, "bare": op})
    results, _ = assess(p, (a, b), 1, z, {(a, b): op}, {})
    assert results["attached"] == results["reference"]
    assert results["reference"]["target"] == 1 and results["hold"]["target"] == 0
    moves = z["results"]["hold"]["moves"]
    with pytest.raises(ValueError):
        restore(p, a, b, -6.0, moves)
    with pytest.raises(ValueError):
        restore(p, a, b, 6.0, moves + moves)
    with pytest.raises(ValueError):
        restore(p, a, b, 6.0, [*moves, ["wrong", 0, [0, 0]]])
