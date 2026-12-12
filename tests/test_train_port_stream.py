import pytest

torch = pytest.importorskip("torch")
from anonymous_pattern import CLOSE, END, FREE, NEXT, OPEN
from train_port_stream import Plan, expand, factor, trajectory


def test_edge_free_panels_and_split_runs_round_trip():
    seq = [FREE] * 4 + [NEXT, FREE, OPEN, FREE, NEXT, CLOSE, FREE, FREE, END]
    events, gaps = factor(seq)
    assert events == [NEXT, OPEN, NEXT, CLOSE, END]
    assert gaps == [4, 1, 1, 0, 2]
    assert expand(events, gaps) == seq
    assert trajectory(events) == [
        [NEXT, 0, 0, 0],
        [OPEN, 1, 0, 0],
        [NEXT, 1, 1, 1],
        [CLOSE, 2, 0, 1],
        [END, 2, 1, 0],
    ]
    with pytest.raises(ValueError):
        trajectory([NEXT, CLOSE, END])
    with pytest.raises(ValueError):
        expand(events, [1] * 5)


def test_action_logit_is_causal_and_gaps_cannot_leak():
    seq = torch.tensor([trajectory([OPEN, OPEN, CLOSE, CLOSE, END])])
    lens = torch.tensor([5])
    x = torch.ones((1, 5))
    net = Plan(5).eval()
    other = seq.clone()
    other[0, 1, 0] = OPEN + 1
    assert torch.equal(net(x, seq, lens)[:, :2], net(x, other, lens)[:, :2])
    gaps = Plan(5, True).eval()
    extra = torch.cat((seq, torch.full_like(seq[:, :, :1], 2)), 2)
    assert torch.equal(gaps(x, seq, lens), gaps(x, extra, lens))
