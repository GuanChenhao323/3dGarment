import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from anonymous_pattern import CLOSE, END, FREE, NEXT, OPEN, PAD
from contact_guided_search import Contacts, potentials
from score_anonymous_beam import shape
from train_contact_counts import BINS, FIELDS, counts


def test_many_parallel_and_self():
    tokens = [OPEN] * 5 + [NEXT, OPEN, CLOSE] + [CLOSE] * 5 + [END]
    assert counts(shape(tokens)[1]) == [6, 2, 1, 1, 1, 1, 1]


def test_restart_pointer_and_reparenting():
    torch.set_num_threads(1)
    torch.manual_seed(615)
    p = torch.rand(1, len(FIELDS), BINS).softmax(-1)
    prior = torch.rand(len(FIELDS), BINS).softmax(-1)
    table = potentials(p, prior)
    tracks = Contacts(1)
    seq = [
        OPEN,
        OPEN,
        OPEN,
        OPEN,
        OPEN,
        NEXT,
        OPEN,
        CLOSE + 3,
        CLOSE,
        OPEN,
        CLOSE + 2,
        NEXT,
        CLOSE,
        CLOSE,
        CLOSE,
        CLOSE,
        END,
    ]
    panel = 0
    for t in seq:
        z = tracks.bonus(torch.tensor([panel]), torch.tensor([False]), table)[0, t]
        tracks.update(torch.tensor([0]), torch.tensor([t]), torch.tensor([panel]))
        expect = sum(
            float(table[int(t == END)][0, k, j]) for k, j in enumerate(tracks.total[0])
        )
        assert float(z) == pytest.approx(expect, abs=2e-6)
        panel += int(t == NEXT)
    assert tracks.total.tolist() == [counts(shape(seq)[1])]
    assert tracks.bonus(torch.tensor([panel]), torch.tensor([True]), table)[0, PAD] == z
    a = Contacts(2)
    a.update(torch.tensor([0, 0]), torch.tensor([OPEN, FREE]), torch.tensor([0, 0]))
    a.update(torch.tensor([1, 0]), torch.tensor([FREE, CLOSE]), torch.tensor([0, 0]))
    assert a.total.tolist() == [[0] * 7, [1, 1, 1, 0, 0, 0, 0]]


def test_uniform_guide():
    p = torch.ones(len(FIELDS), BINS) / BINS
    assert all(t.abs().max() == 0 for t in potentials(p[None], p))
