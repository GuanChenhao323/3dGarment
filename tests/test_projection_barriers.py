import numpy as np
import pytest

from experiments.structure.projection_barriers import relaxed
from sewable.core.geometry import CubicBezier, Line, QuadBezier


def test_line_box():
    assert relaxed(Line([0, 0], [50, 0])) == (30.0, 70.0)
    assert relaxed(Line([0, 0], [2, 1]))[0] == 0
    with pytest.raises(ValueError):
        relaxed(Line([0, 0], [1, 1]), -1)


@pytest.mark.parametrize(
    "edge",
    [
        QuadBezier([0, 0], [4, 70], [40, 1]),
        CubicBezier([0, 0], [20, 1], [40, 2], [90, 3]),
    ],
)
def test_corner_envelope(edge):
    rng = np.random.default_rng(45)
    original = np.array(edge.pts)
    lo, hi = relaxed(edge)
    assert np.allclose(original, edge.pts)
    assert np.allclose(relaxed(edge, 0), edge.length())
    for _ in range(100):
        v = rng.normal(size=original.shape)
        v *= 10 * rng.random((len(v), 1)) / np.abs(v).sum(axis=1, keepdims=True)
        new = type(edge)(*(original + v))
        assert lo <= new.length() <= hi
