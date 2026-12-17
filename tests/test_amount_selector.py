import math

import numpy as np
import torch
from train_amount_selector import (
    Predictor,
    hit_table,
    pack,
    prepare,
    receiver,
    select,
    span,
)


def test_receiver_direction_with_canonical_endpoint_reversal():
    for flag in range(4):
        for c in (1, 2, 3, 4, 5, 6):
            endpoints = [2, 9] if flag < 2 else [9, 2]
            assert (
                receiver(("x", "y"), [(2, 1, flag)], {"x": 0, "y": 8}, 0, c)
                == endpoints[c % 2]
            )


def test_contours_close_separately():
    steps = np.array([[5, 0], [6, 0], [4, 0], [3, 0], [4, 0], [7, 0], [4, 0], [2, 0]])
    values = np.zeros((8, 6))
    values[:, :2] = np.arcsinh(
        np.array([[0, 0], [3, 0], [3, 4], [0, 0], [10, 0], [13, 4], [13, 0], [0, 0]])
        / 120.0
    )
    assert np.allclose(span(steps, values), [3, 4, 5, 0, 5, 4, 3, 0])


def test_receiver_mm_threshold_and_median_tie():
    for c, ratios in [(1, [1.03, 1.07, 1.1]), (6, [1.2, 1.4, 1.7])]:
        values, mid, hits = hit_table(c, np.log(ratios), [20, 120, 80])
        assert select({"values": values, "middle": mid}, np.zeros(len(values))) == mid
        for r, L, row in zip(ratios, [20, 120, 80], hits, strict=True):
            assert row.tolist() == [
                L * abs(r - v - int(c < 3)) / r <= 3 for v in values
            ]


def test_shuffle_and_initial_prior():
    records, rows, targets, stats = prepare(
        {(7, (1,), 0): [(i, math.log(1 + 0.01 * i), 200) for i in range(10)]}, 10
    )
    assert stats["variable"] == 10
    assert torch.equal(*(a.reshape(10, -1).sum(0) for a in targets.values()))
    b, c, t, w = pack(rows)
    assert b[-1] == len(c) == len(t) and np.isclose(float(w.sum()), 10)
    net = Predictor(4, records)
    assert torch.equal(net(torch.randn(3, 4)), net.offset.expand(3, -1))
