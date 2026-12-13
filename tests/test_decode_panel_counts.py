import json

import pytest
import torch
from anonymous_model import Anonymous
from anonymous_pattern import CLOSE, END, FREE, NEXT, OPEN
from beam_prefix import Prefix
from decode_panel_counts import decode, restrict
from train_panel_counts import extract
from train_remaining_counts import Residual


def test_closed_budget():
    m = restrict((1, 3, 0, 1), [0, 0, 0], True)
    assert m.sum() == 1 and m[END]
    m = restrict((0, 3, 1, 0), [0, 0, 0], False)
    assert m.sum() == 1 and m[NEXT]
    m = restrict((0, 0, 0, 0), [1, 1, 0], True)
    assert m[OPEN] and not m[CLOSE] and not m[FREE]
    with pytest.raises(ValueError):
        restrict((0, 0, 0, 0), [0, 1, 0], True)


def test_decode_preserves_mixed_panel_plans():
    net = Prefix(Anonymous(2), Residual()).eval()
    plans = [[(0, 0, 4), (1, 1, 2)], None, [(2, 0, 1), (0, 2, 1)]]
    inputs = torch.zeros(3, 2)
    rows = decode(net, inputs, plans)
    assert rows == json.loads(json.dumps(rows))
    assert [extract(r["actions"]) if r["actions"] else None for r in rows] == plans
