import pytest
import torch
from anonymous_pattern import CLOSE, END, FREE, NEXT, OPEN
from torch import nn
from train_part_aux import objective, panel_labels, states
from train_port_stream import Plan
from train_position_stream import paired


def test_roles():
    obj = {
        "panels": [{"name": n, "edges": [0] * 3} for n in ("A", "B")],
        "stitches": [[["A", 0], ["A", 1], 0], [["A", 2], ["B", 0], 0]],
    }
    t = [OPEN, CLOSE, OPEN, NEXT, CLOSE, FREE, FREE, END]
    assert panel_labels(obj, t) == [(0, "A", 3), (4, "B", 1)]
    obj["stitches"][0][-1] = 1
    with pytest.raises(ValueError):
        panel_labels(obj, t)


def test_aux():
    net = Plan(4).eval()
    aux = nn.ModuleList([nn.Linear(96, 4), nn.Linear(96, 5)])
    x = torch.randn(1, 4)
    rows = paired([OPEN, FREE, CLOSE, END])[0]
    a = torch.full((4, 2), -1)
    a[0] = torch.tensor([1, 2])
    r = torch.cat([rows, a], 1)[None]
    h = states(net, x, r)
    torch.testing.assert_close(net.next_event(h), net(x, r[:, :, :4], None))
    plain, terms = objective(net, aux, x, r, "plain")
    torch.testing.assert_close(plain, terms[0])
    loss, s = objective(net, aux, x, r, "both")
    torch.testing.assert_close(loss, s[0] + 0.05 * s[1:].sum())
    loss.backward()
    assert all(p.grad is not None for p in aux.parameters())
    r[:, :, 4:] = 0
    r[:, 0, 0] = FREE
    torch.testing.assert_close(states(net, x, r)[:, 0], h[:, 0])
