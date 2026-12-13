import torch
from train_amount_text import K, median, rotate


def test_rotate_only_nonmissing_descriptions():
    w = torch.tensor([[0.0, 0.0], [1.0, 2.0], [0.0, 0.0], [2.0, 3.0], [3.0, 4.0]])
    v = rotate(w)
    assert torch.equal(w[[0, 2]], v[[0, 2]])
    assert (w[[1, 3, 4]] != v[[1, 3, 4]]).all()
    assert torch.equal(w.sum(0), v.sum(0))


def test_median_support():
    a = torch.full((2, K), -100.0)
    a[0, 0] = a[1, -1] = 0
    lo, hi = median(a)
    assert abs(lo - 1.1) < 1e-6 and abs(hi - 3) < 1e-6
