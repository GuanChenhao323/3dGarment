import torch
from train_garment_modes import Mixture, likelihood, mixture_loss, outputs


def test_one_latent_per_design():
    gate = torch.tensor([[0.5, 0.5]]).log()
    ell = torch.tensor([[0.9, 0.1], [0.1, 0.9]]).log()
    idx = torch.tensor([0, 0])
    assert torch.allclose(
        mixture_loss(gate, ell, idx, True), -torch.tensor(0.09).log() / 2
    )
    assert torch.allclose(
        mixture_loss(gate, ell, idx, False), -torch.tensor(0.25).log() / 2
    )
    for shared in (False, True):
        assert torch.allclose(
            mixture_loss(gate, ell[:1], idx[:1], shared), -torch.tensor(0.5).log()
        )


def test_symmetry_and_gradient():
    torch.manual_seed(10)
    model = Mixture()
    x = torch.randn(6, 2, 392)
    idx = torch.tensor([0, 0, 0, 1, 1, 1])
    y = torch.tensor(
        [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.3], [4.0, 0.4], [0.0, 0.0]]
    )
    out = model(x, idx, 2)
    z = likelihood(out, y)
    other = y.clone()
    other[3:5, 0] = torch.tensor([4.0, 3.0])
    assert z.shape == (6, 4) and torch.allclose(
        z, likelihood(model(x.flip(1), idx, 2), other)
    )
    mixture_loss(out[0], z, idx, True).backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())
    assert len(outputs(model(x, idx * 0, 1))["marginal"]) == 6
    assert likelihood(out, y * 0).shape == z.shape
