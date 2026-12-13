import pytest
import torch
from anonymous_pattern import CLOSE, END, FREE, NEXT, OPEN
from beam_anonymous import search
from continue_contact_images import extend, select
from train_port_stream import Plan


def test_greedy_and_forced():
    torch.manual_seed(12)
    torch.set_num_threads(1)
    model = Plan(3).eval()
    with torch.no_grad():
        model.next_event.weight.zero_()
        model.next_event.bias.fill_(-10)
        for t, v in ((END, 8), (NEXT, 7), (CLOSE, 6), (OPEN, 5), (FREE, 4)):
            model.next_event.bias[t] = v
    x = torch.randn(2, 3)
    base = search(model, x, 1)
    assert all(base)
    p = [OPEN, FREE, FREE, NEXT, CLOSE, FREE, FREE, END]
    a, b = extend(model, x, [[], p])
    assert a["actions"] == base[0][0]["actions"]
    assert abs(a["logp"] - base[0][0]["logp"]) < 1e-4
    assert b["actions"] == p
    with pytest.raises(ValueError):
        extend(model, x, [[NEXT], []])


def test_failed_and_selection():
    p = {
        0: {"ok": 0},
        1: {"ok": 1, "actions": [1], "logp": -3, "local": [1, 2]},
        2: {"ok": 1, "actions": [2], "logp": -1, "local": [2]},
    }
    assert select(p, [0])["mean"] is None
    assert select(p, [0, 1, 2]) == {"mean": 2, "priority": 1, "overlap": 1}
