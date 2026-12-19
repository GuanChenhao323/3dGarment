from itertools import product

import numpy as np
import pytest
import torch
from decode_boundary_bundles import Decoder
from seam_owners import energy, factors, presence
from train_anchored_links import anchors, losses
from train_typed_links import Slots

KEYS = [("a",), ("b",), ("a", "a"), ("a", "b")]
VOCAB = [
    [(), (1, 1, 0), (1, 0, 0)],
    [(), (1, 0, 0)],
    [(), ((0, 1, 0),)],
    [(), ((0, 0, 0),)],
]


def test_gate_keeps_true_negative_and_joins():
    y = torch.tensor(
        [[1, 3, 6, 7], [2, 4, 5, 8], [1, 3, 6, 7], [0, 4, 5, 7], [0, 3, 5, 7]]
    )
    gate, c = anchors(KEYS, VOCAB, y)
    assert c["owners"] == [-1, -1, 0, 1]
    assert c["positive"] == 3 and c["kept"] == 2
    assert gate[:, 3].tolist() == [False, True, False, True, False]
    y[0, 3] = 8
    with pytest.raises(ValueError):
        anchors(KEYS, VOCAB, y)


def test_no_gradient_for_inactive_link():
    net = Slots(2, VOCAB)
    z = losses(net, torch.ones(1, 2), torch.tensor([[0, 3, 5, 7]]), None, None, "typed")
    (z * torch.tensor([[1.0, 1.0, 0.0, 0.0]])).sum().backward()
    assert not net.net[-1].bias.grad[5:].count_nonzero()
    assert net.net[-1].bias.grad[:5].count_nonzero()


def test_exhaustive_scores_and_offsets():
    dec = Decoder(KEYS, VOCAB)
    owners = [-1, -1, 0, 1]
    raw = np.array([1.0, 0.5, 0.7, 0.0, -0.6, 7.0, 10.0, -10.0, 50.0])
    assert presence(dec, raw) == ["a"]
    plan = factors(dec, owners, raw)
    shift = raw + np.array([23.0, -13.0, 30.0, 8.0])[dec.groups]
    other = factors(dec, owners, shift)
    n = 0
    for ids in product(*(range(len(v)) for v in VOCAB)):
        v = dec.A @ np.isin(dec.ind, dec.offsets[:-1] + ids).astype(float)
        if np.any(v < dec.lo) or np.any(v > dec.hi):
            continue
        n += 1
        a = energy(dec, owners, raw, ids, plan)
        b = energy(dec, owners, shift, ids, other)
        assert a == pytest.approx(b)
    assert n == 2
    with pytest.raises(ValueError):
        energy(dec, owners, raw, [0, 0, 1, 0], plan)
    with pytest.raises(ValueError):
        factors(dec, [-1, -1, 1, 1], raw)


def test_roster_turnover_and_renaming():
    from grade_anchored_links import diagnose

    local = {"present": ["a", "b", "d"], "rotated": ["a", "b", "c"]}
    v = diagnose(["a", "b", "c"], local, ["b", "c", "e"], True)
    assert (
        v["rotation"]
        == v["restored"]
        == v["removed"]
        == v["inserted"]
        == v["dropped"]
        == 1
    )
    assert v["right_graph_wrong_names"] == 1
    assert not v["wrong_graph_right_names"]
    fail = diagnose(["a", "b", "d"], local, None, False)
    assert fail["failed"] == fail["lost_set"] == 1 and fail["dropped"] == 3
