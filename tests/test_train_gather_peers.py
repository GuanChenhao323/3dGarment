import numpy as np
import pytest
import torch
from train_gather_peers import Peers, exchange, partition


def test_exchange_is_local():
    g, p = partition([0, 3, 1], np.random.default_rng(1))
    u = torch.tensor([1.0, 3.0, 10.0, 50.0])
    w = torch.eye(4)
    w[0, 1] = w[1, 0] = 1
    torch.testing.assert_close(
        exchange(u, w, g, "peers", p), torch.tensor([2.0, 2.0, 10.0, 50.0])
    )
    torch.testing.assert_close(exchange(u, w, g, "single", p), u)
    torch.testing.assert_close(
        exchange(u, w, g, "shuffled", torch.tensor([2, 1, 0, 3])),
        torch.tensor([1.0, 6.5, 6.5, 50.0]),
    )
    with pytest.raises(ValueError):
        exchange(u, w, g, "shuffled", torch.tensor([0, 1, 3, 2]))


def test_context_equivariance():
    g, p = partition([4, 1], np.random.default_rng(7))
    net = Peers()
    x = torch.randn(5, 392)
    y, (i, j, _v) = net(x, g, "peers", p)
    assert len(i) == 12 and torch.all(g[i] == g[j]) and not (i == j).any()
    z, _ = net(x[p], g, "peers", p)
    torch.testing.assert_close(y[p], z)
    assert net(x, g, "single", p)[0][-1].item() == y[-1].item()
    y.sum().backward()
    assert net.key.weight.grad.abs().sum() > 0
