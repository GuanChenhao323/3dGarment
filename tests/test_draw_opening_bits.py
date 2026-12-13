import pytest
import torch
from anonymous_pattern import plan
from draw_opening_bits import fill, flags
from probe_opening_bits import canonical
from train_port_stream import Plan


def test_fill():
    torch.manual_seed(9)
    net = Plan(16).eval()
    x = torch.zeros(3, 16)
    a = [7, 6, 8, 3, 9, 9, 9, 2]
    b = canonical(a)
    p, q, r = fill(net, x, [a, b, None])
    assert p == q and canonical(q) == b and r is None
    assert flags(p, a) == [int(i in (0, 2)) for i in plan(p)[2]]
    with pytest.raises(ValueError):
        flags(p, [8, *a[1:]])
