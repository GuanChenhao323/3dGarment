import pytest
import torch

from experiments.structure import train_command_counts as fit


def test_feasible_mask_respects_coupled_minima():
    opts = [[], [([1, 2], [], 1), ([3, 4], [], 3)], [([5, 1], [], 2)]]
    menus = fit.option_counts(opts)
    states = fit.feasible(menus, [1, 2])
    assert states == {(1, 3), (3, 1)}
    assert fit.relative(states) == {(0, 2): (1, 3), (2, 0): (3, 1)}
    y = torch.tensor([[1, 2], [0, 2]])
    classes, mask, t = fit.supervision(opts, y, torch.tensor([[2, 3], [0, 3]]))
    assert classes == [[0, 0], [0, 2], [2, 0]]
    assert mask.tolist() == [[False, True, True], [True, False, False]]
    assert t.tolist() == [2, 0]
    assert fit.encode(y, [2, 1]).tolist() == [[0, 1, 0], [0, 0, 0]]
    with pytest.raises(ValueError):
        fit.encode(y, [1, 2])
