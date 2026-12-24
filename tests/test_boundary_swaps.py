import numpy as np
import pytest

from experiments.structure.boundary_swaps import (
    carry,
    chords,
    points,
    replace,
    transform,
    witness,
)
from sewable.core.geometry import Arc, Line
from sewable.core.pattern import Panel, Pattern


def shape(v):
    pairs = [(i, (i + 1) % len(v)) for i in range(len(v))]
    return Pattern(
        "test", {"r": Panel("r", v, pairs, [Line(v[i], v[j]) for i, j in pairs])}, []
    )


def test_separate_size_turn_and_shape():
    x = np.array([[0.0, 0.0], [40.0, 0.0], [40.0, 15.0], [0.0, 15.0]])
    turn = np.array([[0.0, 1.0], [-1.0, 0.0]])
    y = 2 * x @ turn + 120.0
    for key, want in (
        ("heading", x @ turn),
        ("span", 2 * x),
        ("size", 2 * x),
        ("turn", x @ turn),
        ("both", y),
    ):
        z = replace(x, y, key)
        np.testing.assert_allclose(chords(z), chords(want), atol=1e-7)
        np.testing.assert_allclose(z.mean(0), x.mean(0))


def test_arc_transport_scales_and_keeps_branch():
    arc = Arc([0.0, 0.0], [40.0, 0.0], 50.0, True)
    q = carry(arc, np.array([2.0, 3.0]), np.array([2.0, 83.0]))
    assert q.large_arc and q.radius == 100.0
    assert q.length() == pytest.approx(arc.length() * 2)
    assert carry(arc, np.zeros(2), np.zeros(2)) is None


def test_shifted_witness_and_flip():
    x = np.array([[0.0, 0.0], [20.0, 0.0], [40.0, 35.0], [0.0, 30.0]])
    p = shape(x)
    g = shape(np.roll(x, 1, axis=0) + 32.0)

    def data(i, f=1):
        return {"r": 4}, [(("r", i), ("r", i + 2), f)]

    t = witness(p, g, data(0), data(1))
    assert t == {("r", i): ("r", (i + 1) % 4) for i in range(4)}
    np.testing.assert_allclose(points(transform(p, g, t, "copy").panels["r"]), x + 32)
    with pytest.raises(ValueError):
        witness(p, g, data(0), data(1, 0))
