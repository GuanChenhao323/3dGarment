import torch
from anonymous_model import Anonymous
from anonymous_pattern import CLOSE, END, FREE, OPEN
from beam_prefix import Prefix
from probe_panel_order import permit, replay
from train_remaining_counts import Residual


def test_masks_separate_side_flip_and_pointer():
    def allowed(m):
        a = permit(torch.tensor([OPEN + 2, CLOSE + 1]), torch.tensor([0, 3]), m)
        return [torch.where(v)[0].tolist() for v in a]

    assert allowed("side")[0] == [OPEN + 2, OPEN + 3]
    assert allowed("flip")[0] == [OPEN, OPEN + 2]
    assert allowed("opening") == [[OPEN + 2], [CLOSE, CLOSE + 1, CLOSE + 2]]
    assert allowed("pointer") == [list(range(OPEN, CLOSE)), [CLOSE + 1]]


def test_replay_handles_padding():
    net = Prefix(Anonymous(2), Residual()).eval()
    tokens = [[OPEN, FREE, CLOSE, END], [OPEN + 2, OPEN + 1, CLOSE + 1, CLOSE, END]]
    rows = replay(net, torch.zeros(2, 2), tokens)
    assert rows[1]["pointer"][2:] == tokens[1][2:]
    assert rows[0]["opening"] == tokens[0]
