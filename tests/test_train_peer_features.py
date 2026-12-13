import pytest
import torch
from train_gather_peers import Peers
from train_peer_features import Features, pool


def test_hidden_pool():
    x = torch.tensor([[1.0, 0.0], [2.0, 0.0], [0.0, 1.0]])
    g = torch.tensor([1, 1, 2])
    p = torch.tensor([1, 0, 2])
    w = torch.tensor([[1.0, 0.5, 0.0], [0.5, 1.0, 0.0], [0.0, 0.0, 1.0]])
    torch.testing.assert_close(pool(x, w, g, "single", p), x)
    torch.testing.assert_close(
        pool(x, w, g, "peers", p),
        torch.tensor([[4 / 3, 0.0], [5 / 3, 0.0], [0.0, 1.0]]),
    )
    with pytest.raises(ValueError):
        pool(x, w, g, "shuffled", torch.tensor([0, 2, 1]))


def test_frozen():
    torch.manual_seed(1212)
    model = Features()
    frozen = Peers()
    a = torch.randn(3, 392, requires_grad=True)
    y, _ = model(a, torch.tensor([0, 0, 1]), "peers", torch.arange(3), frozen)
    y[0].backward()
    assert all(p.grad is None for p in frozen.parameters())
    assert a.grad[1].abs().sum() > 0 and not a.grad[2].any()
    assert model.phi[0].weight.grad.abs().sum() > 0
