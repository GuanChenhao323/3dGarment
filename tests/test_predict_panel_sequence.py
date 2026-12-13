import pytest
import torch
from anonymous_pattern import CLOSE, END, FREE, LIMIT, MAX_LIVE, NEXT, OPEN, PAD
from predict_panel_sequence import distinct, legal, limits, update

BANK = {10: (CLOSE, OPEN, FREE), 11: (OPEN, CLOSE, FREE), 12: (OPEN, FREE, FREE)}


def test_prefix_range():
    b = limits(BANK)
    s = torch.zeros(4, 5, dtype=torch.long)
    s[1, 2] = MAX_LIVE
    s[2, 4] = LIMIT - 3
    ok = legal(s, torch.tensor([False, False, False, True]), b, True)
    assert not ok[0, 10] and ok[0, 11]
    assert ok[1, 10] and not ok[1, 11] and not ok[1, OPEN]
    assert not ok[2, 10:].any()
    assert ok[3].sum() == 1 and ok[3, PAD]
    assert not legal(s, torch.zeros(4, dtype=torch.bool), b, False)[:, 10:].any()
    with pytest.raises(ValueError):
        limits({10: (OPEN, OPEN, END)})


def test_advance():
    b = limits(BANK)
    for k in [11, 12]:
        x = torch.zeros(1, 5, dtype=torch.long)
        y = update(x, torch.tensor([k]), b)
        for t in (*BANK[k], NEXT):
            x = update(x, torch.tensor([t]), b)
            if t != NEXT:
                assert not legal(x, torch.tensor([False]), b, True)[0, 10:].any()
        assert torch.equal(x, y)
        assert legal(y, torch.tensor([False]), b, True)[0, END].item() == (k == 11)


def test_duplicates():
    a = [11, END]
    b = [*BANK[11], NEXT, END]
    c = [OPEN, FREE, CLOSE, NEXT, END]
    p, n = distinct([(a, -1.0), (b, -2.0), (c, -3.0)], BANK)
    assert n == 1 and len(p) == 2 and p[0]["tokens"] == a
    assert p[1]["novel"] == 1 and p[0]["novel"] == 0
