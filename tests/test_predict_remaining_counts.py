import numpy as np
import pytest

torch = pytest.importorskip("torch")
from anonymous_model import Anonymous
from anonymous_pattern import CLOSE, END, FREE, NEXT, OPEN, START
from predict_remaining_counts import increment, propose
from train_remaining_counts import Residual, counters


def test_decoder_counter_uses_previous_masked_action():
    actions = np.array([OPEN, FREE, FREE, NEXT, CLOSE, FREE, FREE, END])
    prefix, _ = counters(actions)
    prev = torch.tensor([START, *actions[:-1]])
    assert increment(prev).cumsum(0).tolist() == prefix.tolist()


def test_same_legality_and_no_leaked_hooks():
    net = Anonymous(2).eval()
    with torch.no_grad():
        net.next_event.weight.zero_()
        net.next_event.bias.zero_()
        for token, val in ((END, 5), (CLOSE, 4), (OPEN, 3), (FREE, 2)):
            net.next_event.bias[token] = val
    x = torch.ones((2, 2))
    base = net.propose(x, True)
    assert base[0]["actions"] == [OPEN, CLOSE, OPEN, CLOSE, END]
    assert propose(net, x, Residual().eval(), None) == base

    class Capture:
        def __init__(self):
            self.c = []

        def __call__(self, h, c):
            self.c.append(c.clone())
            return torch.zeros_like(net.next_event.bias)

    head = Capture()
    assert propose(net, x, head, torch.tensor([[0, 1], [0, 2]])) == base
    assert [v[0, 1].item() for v in head.c] == [1, 0, 0, -1, -1]
    assert net.propose(x, True) == base
    assert len(head.c) == 5
    with pytest.raises(ValueError):
        propose(net, x, head, torch.ones((1, 2)))
