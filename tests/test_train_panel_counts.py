import pytest
import torch
from anonymous_pattern import CLOSE, END, FREE, NEXT, OPEN
from train_panel_counts import BOS, STOP, Planner, examples, extract, propose


def test_plan_includes_self_and_isolated():
    p = extract([OPEN, FREE, CLOSE, NEXT, FREE, FREE, FREE, END])
    assert p == [(1, 1, 1), (0, 0, 3)]
    rows = examples(p)
    assert rows[0].tolist() == [BOS, 0, 0, 0, 1]
    assert rows[-1].tolist() == [3, 0, 2, 0, STOP]
    assert examples([(2, 0, 1), (0, 2, 1)])[3:6, 3].tolist() == [2, 2, 2]


@pytest.mark.parametrize("p", [[], [(0, 0, 3)], [(0, 1, 2)], [(1, 0, 2)], [(1, 1, 0)]])
def test_impossible(p):
    with pytest.raises(ValueError):
        examples(p)


def test_stop_only_after_closing():
    net = Planner(2).eval()
    with torch.no_grad():
        net.out.weight.zero_()
        net.out.bias.zero_()
        net.out.bias[STOP] = 2
        net.out.bias[1] = 1
    assert propose(net, torch.zeros(2, 2)) == [[(1, 1, 1)]] * 2
    with torch.no_grad():
        net.out.bias[0] = 1.5
    assert propose(net, torch.zeros(2, 2)) == [None, None]
