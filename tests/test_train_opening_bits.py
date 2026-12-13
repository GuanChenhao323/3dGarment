import pytest
import torch
from train_opening_bits import recode


def test_flag_only():
    t = torch.tensor([[i, 0, 0, 0] for i in [7, 6, 8, 3, 9, 9, 9, 2]])
    labels = [0, 4, 1, -1, -1, -1, -1, -1]
    for m, expected in [("canonical", [5, 6, 6]), ("typed", [5, 8, 6])]:
        (b,), cnt = recode([t], labels, m)
        assert b[:3, 0].tolist() == expected
        assert torch.equal(b[3:], t[3:])
        assert cnt["gather"] == 1 and cnt["openings"] == 3
    with pytest.raises(ValueError):
        recode([t], [-1] * 8, "typed")
