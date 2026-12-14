import torch
from train_amount_mask import Masked


def test_matched_mask():
    x = torch.ones(20, 1440)
    j = torch.arange(20)
    a = Masked(x, "tile")
    b = Masked(x, "scalar")
    for _ in range(2):
        u, v = (m[j].reshape(20, 144, 10) for m in (a, b))
        assert torch.equal(u[:, :, 0], v[:, :, 0])
        assert (u == u[:, :, :1]).all() and (v != v[:, :, :1]).any()
        assert 0.93 < u.mean() < 1.07 and 0.93 < v.mean() < 1.07
        assert (u[0] != u[1]).any()
    assert x.eq(1).all()


def test_paired_counts():
    from probe_amount_mask import tables

    a = {"tile": [1, 1], "scalar": [0, 5], "cells_law": [0, 6]}
    r = tables(
        [
            {"train": [a], "val": [a], "blind": [a, a]},
            {"train": [], "val": [], "blind": []},
        ]
    )
    assert r["mask.csv"][-2]["hits"] == 2
    assert r["mask_pairs.csv"][-1]["delta"] == -4000
