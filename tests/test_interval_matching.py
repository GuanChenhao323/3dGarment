import numpy as np
import pytest

from experiments.structure import interval_matching as alg


def line(a, b):
    return np.linspace(a, b, 257)


def test_wrapped_and_disjoint():
    assert alg.segments([0, 1, 2, 3, 4, 5, 6], {1, 4}) == [[1], [2, 3], [4], [5, 6, 0]]
    assert alg.segments([0, 1, 2], {1, 2, 0}) == [[0], [1], [2]]
    with pytest.raises(ValueError):
        alg.segments([0, 1], set())


def test_split_polyline_and_corner():
    a, b, c, d = (0, 0), (7, 0), (10, 0), (10, 5)
    x = alg.sample([line(a, c), line(c, d)], 2)
    y = alg.sample([line(a, b), line(b, c), line(c, d)], 1)
    np.testing.assert_allclose(x, y, atol=1e-10)
    np.testing.assert_allclose(x[10], c)
    assert np.linalg.norm(x[10] - alg.sample([line(a, d)], 2)[10]) > 3


def test_zero_curve():
    np.testing.assert_allclose(
        alg.sample([line((5, 4), (5, 4))], 2), np.tile([5, 4], (16, 1))
    )
