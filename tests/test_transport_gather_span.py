import numpy as np
import pytest
from transport_gather_span import shift


def test_closure():
    x = np.array([[0.0, 0.0], [5.0, 0.0], [5.0, 5.0], [0.0, 5.0]])
    y = x.copy()
    y[1, 0] += 2
    for a, f, expected in [
        ([0], [2], [2, 0, -2, 0]),
        ([0], [], [0] * 4),
        ([0, 2], [], [1, 0, -1, 0]),
        ([0], [1, 3], [2, -1, 0, -1]),
    ]:
        h = shift(x, y, a, f)
        np.testing.assert_allclose(h.sum(0), 0)
        np.testing.assert_allclose(
            np.roll(h, -1, axis=0) - h, np.column_stack([expected, np.zeros(4)])
        )
        np.testing.assert_allclose(h, shift(x, y + 10, a, f))
        u = shift(
            np.roll(x, 1, axis=0),
            np.roll(y, 1, axis=0),
            [(i + 1) % 4 for i in a],
            [(i + 1) % 4 for i in f],
        )
        np.testing.assert_allclose(h, np.roll(u, -1, axis=0))
    with pytest.raises(ValueError):
        shift(x, y, [0], [0])
