import torch
from anonymous_pattern import CLOSE, END, FREE, NEXT, OPEN
from probe_live_address import cause, compare


def test_categories():
    assert cause(FREE, NEXT) == "free"
    assert cause(END, OPEN) == "delimiter"
    assert cause(OPEN, CLOSE) == "direction"
    assert cause(OPEN, OPEN + 1) == "attribute"
    assert cause(CLOSE, CLOSE + 1) == "pointer"


def test_mask_and_tie():
    allowed = torch.zeros((2, 12), dtype=torch.bool)
    allowed[:, 9:] = True
    y = torch.zeros((2, 12))
    y[0, 1] = 20
    v = compare([9, 11], y, allowed)
    assert v["first_pointer"] == v["pointer_only"] == v["outside2"] == 1
    assert v["outside8"] == 0
    assert v["first_step"] == 2
