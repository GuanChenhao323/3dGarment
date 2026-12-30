import numpy as np

from experiments.structure.height_target_order import assignments


def test_only_neutral_single_swaps():
    cost = np.array([[0.0, 0.0, 4.0], [0.0, 0.0, 3.0], [3.0, 4.0, 0.0]])
    a, r, s = assignments(cost, [(0, 1), (0, 2)])
    assert a == ((0, 0), (1, 1), (2, 2))
    assert s == [r] and r != a


def test_rectangular_reversal_and_unmatched_target():
    a, r, s = assignments(np.array([[3.0, 1.0, 1.0]]), [(1, 2)])
    assert a == ((0, 1),) and s == [r] and r == ((0, 2),)
    a, r, s = assignments(np.array([[3.0], [1.0]]), [])
    assert a == r == ((1, 0),) and not s
