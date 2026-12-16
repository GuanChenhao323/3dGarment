import numpy as np
from grade_curve_spans import supported


def test_unique_marginal_spans():
    old = np.array([[0.0, 0.0]])
    pts = np.array([[5.0, 0.0], [6.0, 0.0]])
    ref = np.array([[5.5, 0.0], [8.0, 0.0]])
    assert supported(old, pts, ref, 1.0) == 1
    assert supported(old, pts, ref, 2.0) == 2
    assert supported(old, pts, ref, 6.0) == 1
    assert supported(old, pts, ref, 8.0) == 0
