import pytest
import torch
from predict_opening_bits import decode, mask_unused


def test_order_and_type():
    x = [{"actions": [7, 6, 8, 3, 9, 9, 9, 2], "logp": -1.0}]
    b = decode(x, "typed")["beam"][0]
    assert b["actions"][:3] == [5, 6, 6] and b["code"] == x[0]["actions"]
    with pytest.raises(ValueError):
        decode(x, "canonical")
    y = mask_unused(None, None, torch.zeros(2, 10))
    assert y.isfinite().all() and (y.softmax(-1)[:, 7:9] == 0).all()
