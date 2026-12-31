import numpy as np

from experiments.structure.draft_amounts import nearest


def test_codes_direction_and_tie_break():
    menu = np.log([[1.1, 1.1, 1.4], [1.2, 1.1, 1.8]])
    arc = np.array([[10.0, 12.0], [2.0, 1.0], [18.0, 10.0]])
    assert nearest([2, 3, 5], menu, arc, None) == 1
    assert nearest([1, 4, 6], menu, arc, None) == 0
    assert nearest([0, 4, 0], menu, arc, None) == 0
    assert nearest([0], [[0], [0]], arc[:1], None) == 0


def test_receiver_weighting_preserves_vector():
    menu = np.log([[1.1, 1.4], [1.3, 1.7]])
    target = np.zeros((2, 7))
    target[0, 1], target[1, 6] = menu[0, 0], menu[1, 1]
    arc = np.array([[200.0, 200.0], [20.0, 20.0]])
    assert nearest([1, 6], menu, arc, target) == 0
    assert nearest([1, 6], menu, arc[::-1], target) == 1
