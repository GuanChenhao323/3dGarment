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
