import pytest
import torch
from anonymous_pattern import CLOSE, END, FREE, NEXT, OPEN
from predict_contact_order import predict, unpack_tree
from restart_first_panel import assess, collapse, replay, trim
from score_anonymous_beam import shape
from train_port_stream import Plan


def test_reproduce_prefix():
    torch.manual_seed(8)
    net = Plan(3).eval()
    x = torch.randn(2, 3)
    paths = replay(net, x, [(), ()], 12)
    assert [collapse(p) for p in paths] == [
        trim(unpack_tree(z["tree"]), 12) for z in predict(net, x)
    ]
    with pytest.raises(ValueError, match="Illegal"):
        replay(net, x, [(NEXT,), ()], 4)


def test_single_start_is_fixed():
    p = (OPEN + 3, FREE, FREE)
    t = p + (NEXT, CLOSE, FREE, FREE, END)
    graph = shape(t)
    assert assess(graph, p, {t, p + (NEXT,)}) == [1, 1, 1]
    assert assess(graph, p, {t[:3] + (FREE,) + t[3:]}) == [0, 0, 0]
    model = Plan(3).eval()
    paths = replay(model, torch.randn(1, 3), [p + (NEXT,)], 7)[0]
    assert p + (NEXT,) in paths and all(v[:4] == (p + (NEXT,))[: len(v)] for v in paths)
