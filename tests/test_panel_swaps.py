import pytest
import torch
from check_panel_swaps import cycles, describe


def test_direction_and_lower_bound():
    truth = torch.tensor([[0.0], [2.0], [10.0]])
    wrong = truth[[1, 0, 2]]
    a = [0, 1, 2]
    b = [1, 0, 2]
    counts, proof = describe(a, b, 0.0, truth, truth)
    assert proof["dot"] == -4 and counts["reversed"] == 1
    assert not describe(a, b, 0.0, wrong, truth)[0]["reversed"]
    assert not describe(a, b, 0.1, truth, truth)[0]["swap_clean"]
    assert not describe(a, b, 0.0, truth * 0, truth)[0]["reversed"]
    assert not describe(a, [2, 1, 0], 0.0, truth, truth)[0]["neighbor"]


def test_cycle_accounting():
    assert cycles([0, 1, 2], [0, 1, 2]) == []
    assert cycles([4, 3, 2, 1, 0], [3, 4, 0, 2, 1]) == [[4, 3], [2, 0, 1]]
    with pytest.raises(ValueError):
        cycles([0, 1], [1, 1])
    with pytest.raises(ValueError):
        cycles([0, 0], [0, 0])
