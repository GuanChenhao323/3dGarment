import numpy as np
import pytest

torch = pytest.importorskip("torch")
from train_remaining_counts import CLOSE, END, NEXT, OPEN, VOCAB, Residual, counters


def test_pre_action_counts_do_not_leak_the_next_action():
    t = np.array([OPEN, 4, 4, NEXT, 4, CLOSE, 4, END])
    c, goal = counters(t)
    assert goal.tolist() == [1, 1]
    assert c.tolist() == [
        [0, 0],
        [0, 1],
        [0, 1],
        [0, 1],
        [1, 1],
        [1, 1],
        [1, 1],
        [1, 1],
    ]
    with pytest.raises(ValueError):
        counters(t[:-1])
    with pytest.raises(ValueError):
        counters(np.array([OPEN, END]))


def test_zero_initialization_and_exhausted_counts():
    head = Residual()
    h = torch.randn(2, 96)
    c = torch.tensor([[1, 120], [-1, 0]])
    assert torch.equal(head(h, c), torch.zeros(2, VOCAB))
    head.readout[-1].weight.data.fill_(0.01)
    assert torch.equal(head(h, c), head(h, c.clamp_min(0)))
