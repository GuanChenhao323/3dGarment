import numpy as np

from experiments.structure.panel_phase_check import shifted


def test_shift_in_arc_length():
    p = np.array([[0.0, 0.0], [3.0, 0.0], [3.0, 1.0], [0.0, 1.0]])
    np.testing.assert_allclose(shifted(p, 4), [[1, 0], [3, 0], [2, 1], [0, 1]])
    np.testing.assert_allclose(shifted(p * 0, 4), [[0, 0]])
