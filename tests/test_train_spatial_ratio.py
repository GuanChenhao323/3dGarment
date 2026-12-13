import pytest
import torch
from train_spatial_ratio import Spatial, directed, subset


def test_shared_and_local():
    torch.manual_seed(1212)
    m = Spatial()
    z = torch.randn(3, 392)
    means = torch.randn(2, 392)
    cells = torch.randn(2, 1440)
    ids = torch.tensor([0, 0, 1])
    shared = m.attend(z, means, cells, ids, "common")
    local = m.attend(z, means, cells, ids, "local")
    assert torch.equal(shared[0], shared[1])
    assert not torch.allclose(local[0], local[1])
    assert torch.equal(local, m.attend(z, means.flip(0), cells, ids, "local"))
    assert torch.equal(local, m.attend(z, means, cells.flip(0), 1 - ids, "local"))
    assert m(z, means, cells, ids, "local").shape == (3, 257)
    with pytest.raises(ValueError):
        m(z, means, cells, ids, "other")


def test_no_role_in_context():
    x = torch.randn(8, 156)
    idx = torch.arange(8).reshape(4, 2)
    z, mean = directed(x, idx)
    labels = torch.zeros(2, 2, 2)
    labels[0, 1] = torch.tensor([4.0, 0.3])
    a, b, y = subset((x, None, idx, None, None, labels))
    assert torch.equal(a[0], z[0, 1]) and torch.equal(b, mean)
    assert y.shape == (1, 257)
    labels.zero_()
    a, b, y = subset((x, None, idx, None, None, labels))
    assert torch.equal(b, mean) and y.shape == (0, 257)
