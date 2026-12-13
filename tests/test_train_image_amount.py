import numpy as np
import pytest
import torch
from train_image_amount import HIGH, LOW, Amount, lifted, ownership, standard, stats


def test_aligned():
    assert ownership(
        [np.array([0, 1]), np.array([], int), np.array([2])], 3
    ).tolist() == [0, 0, 2]
    with pytest.raises(ValueError):
        ownership([np.array([1, 0])], 2)


def test_width():
    z = torch.randn(4, 392)
    c = lifted(z)
    assert c.shape == (4, 1440)
    assert torch.equal(c[:, :392], z)
    with pytest.raises(ValueError):
        lifted(c)
    with pytest.raises(ValueError):
        Amount()(z, c[:3])


def test_training_statistics():
    x = torch.ones(3, 392)
    assert (standard(x, stats(x)) == 0).all()
    assert (standard(x + 1, stats(x)) == 5).all()


def test_context():
    torch.manual_seed(1212)
    z = torch.ones(2, 392)
    c = torch.randn(2, 1440)
    net = Amount()
    y = net(z, c)
    assert y[0] != y[1] and ((y >= LOW) & (y <= HIGH)).all()
    torch.testing.assert_close(y.flip(0), net(z, c.flip(0)))
    y.sum().backward()
    assert all(p.grad is not None for p in net.parameters())
