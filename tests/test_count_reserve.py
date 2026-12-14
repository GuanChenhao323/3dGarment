import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from anonymous_pattern import CLOSE, FREE, OPEN, VOCAB
from draw_count_reserve import select


def test_preserve_four_and_fill():
    s = torch.full((2, 8, VOCAB), -torch.inf)
    states = torch.zeros((16, 4), dtype=torch.long)
    s[:, :, FREE] = -torch.arange(8).float()
    s[0, 1, OPEN] = -8
    s[1, 1, OPEN] = -10
    values, j = select(s, states)
    assert values[0].tolist() == [0, -1, -2, -3, -4, -5, -6, -8]
    assert values[1].tolist() == [0, -1, -2, -3, -4, -5, -6, -7]
    assert j[0, -1] == VOCAB + OPEN


def test_closing_keeps_total_and_completion_uses_true_score():
    s = torch.full((1, 8, VOCAB), -torch.inf)
    states = torch.zeros((8, 4), dtype=torch.long)
    states[:, 2] = 1
    s[0, :, FREE] = -torch.arange(8).float()
    s[0, 0, CLOSE] = -7.1
    assert select(s, states)[0][0, -1] == -7
    states[7, 3] = 2
    s[0, 7, FREE] = -9
    assert select(s, states)[0][0, -1] == -9
