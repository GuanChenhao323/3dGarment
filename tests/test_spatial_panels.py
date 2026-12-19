import pytest
import torch
from train_spatial_panels import DIM, SEED, combine, parameters, spatial


def test_inputs():
    x = torch.randn(4, DIM)
    z = torch.randn(4, 9, 32, 32)
    keep = z.clone()
    for k in ("fine", "coarse", "rotate"):
        t = combine(x, z, k)
        assert torch.equal(t[:, :DIM], x)
        m = t[:, DIM:].reshape(z.shape)
        assert torch.equal(m[:, :3], keep[:, :3])
        target = keep[:, 3:]
        if k == "rotate":
            target = target.roll(2, 0)
        if k == "coarse":
            target = torch.zeros_like(target)
        assert torch.equal(m[:, 3:], target)
    assert torch.equal(z, keep)
    with pytest.raises(ValueError):
        combine(x, z[:2], "fine")
    with pytest.raises(ValueError):
        combine(x[:3], z[:3], "rotate")


def test_same_model():
    x = torch.randn(4, DIM)
    z = torch.randn(4, 9, 32, 32)
    initial = []
    for arm in ("coarse", "fine"):
        torch.manual_seed(SEED)
        m = spatial([2, 4])
        initial.append(parameters(m))
        y = torch.tensor([[0, 3], [1, 4], [0, 5], [0, 2]])
        loss = m.loss(combine(x, z, arm), y)
        assert torch.isfinite(loss)
        loss.backward()
        g = m.net[0].local[0].weight.grad
        assert g[:, :3].abs().sum() > 0
        assert bool(g[:, 3:].abs().sum() > 0) == (arm == "fine")
    assert len(set(initial)) == 1
