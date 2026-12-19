import numpy as np
import pytest
import torch
from train_interval_neighbors import batches, occurrence, pairs


def test_interval_uses_tightest_training_receiver():
    items = [(5, None, 1.1, 2.0), (5, None, 1.1, 2.0), (0, None, 1.0, 1.0)]
    assert occurrence(
        items, np.log([1.5, 1.5, 1.0]), [150.0, 300.0, 0.0]
    ) == pytest.approx((1.5, 1.485, 1.515))
    with pytest.raises(ValueError):
        occurrence(items, np.log([1.5, 1.4, 1.0]), [150.0, 300.0, 0.0])


def test_positive_neighbors_are_directed_and_exclude_self_padding():
    v = torch.tensor(
        [[[0, 1, 0, 3], [0, 2, 2, 2], [1, 2, 0, 3], [0, 1, 1, 2]]], dtype=torch.float64
    )
    valid = torch.tensor([[1, 1, 1, 0]], dtype=torch.bool)
    eligible, t = pairs(v, valid, "joint")
    assert eligible.sum() == 6 and t.sum() == 1 and t[0, 0, 1]
    assert pairs(v, valid, "role")[1].sum() == 2


def test_balanced_packs_never_mix_options_or_repeat_rows():
    t = np.zeros((195, 6))
    t[:, 3] = np.arange(195)
    t[65:, 0] = 1
    chunks = []
    for idx in batches(t, 1212):
        for group in idx.numpy():
            z = group[group >= 0]
            assert len(z) <= 64 and len(set(t[z, 0])) == 1
            chunks.extend(z)
    assert sorted(chunks) == list(range(len(t)))
