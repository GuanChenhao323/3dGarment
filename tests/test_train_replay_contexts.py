import pytest
import torch
from train_replay_contexts import substitute


def test_swap_at_target_ordinal():
    orig = torch.arange(12).reshape(3, 2, 2)
    new = torch.arange(12, 20).reshape(2, 2, 2)
    result = substitute(orig, new, [[0, 2, 1], [1, 0, 0]])
    assert torch.equal(result[0], new[1])
    assert torch.equal(result[2], new[0].flip(0))
    assert torch.equal(result[1], orig[1])
    assert orig[0, 0, 0] == 0
    for bad in (
        [[0, 2, 1], [0, 1, 1]],
        [[0, 1, 1], [1, 1, 0]],
        [[0, 3, 0]],
        [[0, 1, 2]],
        [[-1, 1, 1]],
    ):
        with pytest.raises(ValueError):
            substitute(orig, new, bad)
