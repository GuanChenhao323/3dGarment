import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
torch = pytest.importorskip("torch")
import numpy as np
from anonymous_pattern import CLOSE, END, FREE, NEXT, OPEN, context
from train_planned_stitches import Planned, aligned, assignment, pack, terms


def test_address_pairs_and_left():
    x = [OPEN, FREE, OPEN + 1, NEXT, CLOSE + 1, CLOSE, FREE, END]
    assert sorted(assignment(x)) == [(0, 4), (2, 5)]
    a = aligned(x)
    assert a[0].tolist() == [2, 0, 1, 0, 2, 1, 0, 2, 1, 1, 2, 0, 1]
    assert a[4].tolist() == [0, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 2, 1]
    assert a[3, -3:].tolist() == a[-1, -3:].tolist() == [0, 0, 0]
    assert a[1, -3:].tolist() == [1, 0, 1]


def test_label_access_and_batch_order():
    x = [OPEN, FREE, CLOSE, END]
    steps = torch.tensor(
        np.column_stack((x, np.array(context(x))[:, :3], aligned(x)))
    ).long()
    r = [(steps, torch.tensor(assignment(x)))] * 2
    ids = np.array([1, 0])
    y = torch.zeros(8, 2)
    y[0, 0] = 1
    y[4, 0] = 3
    batch, z, links = pack(ids, r, np.array([0, 4, 8]), y)
    assert z[:, 0].tolist() == [3, 1]
    net = Planned(4).eval()
    a = torch.ones(2, 4)
    g = terms(net, batch, a, None, None)
    p = terms(net, batch, a, z, links)
    assert g[0] == p[0] and g[1:].sum() == 0 and p[1] > 0
    g.sum().backward()
    assert all(v.grad is None for v in net.relationship.parameters())
