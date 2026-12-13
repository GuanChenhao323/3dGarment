import pytest
import torch
from predict_image_amount import NAMES, Adapter, validate
from train_image_amount import ARMS, Amount, stats


def test_intervention():
    torch.manual_seed(123)
    z = torch.randn(3, 392)
    bank = {a: torch.randn(2, 1440) for a in ARMS[1:]}
    heads = {a: Amount() for a in ARMS}
    a = Adapter(
        heads, {"endpoint": stats(z)}, bank, lambda *args: (None, ("unused",) * 3), 1
    )
    for m in NAMES:
        p, g = a(z, None, m, None)
        assert p.tolist() == a.control(0)[m]
        assert (p.tolist() == a.control(1)[m]) == (m == "single")
        if m == "peers":
            assert g[0] == "unused"
    assert list(NAMES.values()) == ["endpoint", "cells", "projected"]


def test_check():
    rules = {"single": [0, ["gather", 0, 2]]}
    validate({"single": [0.5]}, rules)
    for v in [[], [0.4]]:
        with pytest.raises(ValueError):
            validate({"single": v}, rules)
