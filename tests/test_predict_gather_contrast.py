import pytest
import torch
from predict_gather_contrast import apply_amounts


def test_preserve_donor_and_boundaries():
    a = [0, ["gather", 1, 1.2], ["gather", 0, 1.5]]
    inv = torch.tensor([[0.5, 0.4], [0.4, 1 / 1.1], [1 / 3, 0.5]])
    out = apply_amounts(a, inv)
    assert out[0] == 0 and out[1][:2] == ["gather", 1]
    assert out[1][2] >= 1.1 and out[2][2] == pytest.approx(3)
    with pytest.raises(ValueError):
        apply_amounts(a, inv * 2)
    with pytest.raises(ValueError):
        apply_amounts([["ease", 0, 0.05]], inv[:1])
