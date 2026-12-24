import pytest
import torch

from experiments.structure import learn_seam_size as model


def batch():
    torch.manual_seed(7)
    a = torch.randn(8, 156)
    idx = torch.arange(8).reshape(4, 2)
    size = torch.tensor([[30.0, 40.0], [0.0, 100.0]])
    return a, idx, size


@pytest.mark.parametrize("mode", model.MODES)
def test_exchange_and_bootstrap(mode):
    x, idx, size = batch()
    head = model.Head()
    z = model.design(x, idx, size)
    pred = head(z, size, mode)
    assert torch.equal(size, pred)
    model.loss(pred, size * 1.3, mode).backward()
    assert head.layers[-1].weight.grad.abs().sum() > 0
    with torch.no_grad():
        head.layers[-1].weight.normal_()
    a = head(z, size, mode)
    rev = model.design(x, idx[[1, 0, 3, 2]], size.flip(1))
    b = head(rev, size.flip(1), mode)
    torch.testing.assert_close(a, b.flip(1))
    assert (a >= 0.5 * size).all() and (a <= 2 * size).all()
    if mode == "pair":
        torch.testing.assert_close(a[0, 0] * 4, a[0, 1] * 3)
    assert torch.equal(model.design(x[:, :98], idx, size), z)


def test_transfer_keeps_instruction():
    _, _, size = batch()
    original = torch.tensor([[72.0, 96.0], [20.0, 20.0]])
    goal = model.allocate(original, size)
    torch.testing.assert_close(goal.norm(dim=1), size.norm(dim=1))
    torch.testing.assert_close(goal[:, 0] / goal[:, 1], original[:, 0] / original[:, 1])
    torch.testing.assert_close(goal[0], torch.tensor([30.0, 40.0]))
    assert goal[1, 0] == goal[1, 1]


def test_pair_ignores_direction_in_target():
    _, _, size = batch()
    assert model.loss(size, size.flip(1), "pair") == 0
    assert model.loss(size, size.flip(1), "side") > 0


def test_bad_pairs():
    x, idx, size = batch()
    with pytest.raises(ValueError):
        model.design(x, idx[:-1], size)
    with pytest.raises(ValueError):
        model.allocate(size, size * 0)
    with pytest.raises(ValueError):
        model.loss(size, -size, "pair")
    with pytest.raises(ValueError):
        model.allocate(size, size * float("nan"))
