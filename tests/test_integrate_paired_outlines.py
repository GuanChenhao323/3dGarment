import numpy as np
import pytest
from integrate_paired_outlines import integral

BOX = np.array([[0, 0], [2, 0], [2, 2], [0, 2]], float)


@pytest.mark.parametrize(
    "p,expected",
    [
        (BOX, 1),
        (BOX[::-1], 1),
        (BOX + [2, 0], 0),
        (BOX + [1, 1], 1 / 7),
        (BOX * 0.5, 1 / 4),
        (BOX[[0, 2, 3, 1]], 0.5),
        (BOX[[0, 1, 2]], 0.5),
        (BOX[[0, 0, 1, 2, 3]], 1),
        (np.array([[0, 0], [2, 0], [2, 1], [1, 1], [1, 2], [0, 2]]), 0.75),
    ],
)
def test_integral(p, expected):
    # Non-axis-aligned edges with a common rigid motion.
    for q in (np.eye(2), np.array([[0.6, 0.8], [-0.8, 0.6]])):
        a, b = BOX @ q + 13, p @ q + 13
        assert integral(a, b)[0] == pytest.approx(expected, abs=1e-9)
        assert integral(b, a)[0] == pytest.approx(expected, abs=1e-9)


def test_interior_crossings_between_opposing_slopes():
    a = np.array([[0, 0], [2, 0], [0, 2]])
    b = np.array([[0, 0], [2, 0], [2, 2]])
    assert integral(a, b)[0] == pytest.approx(1 / 3)
