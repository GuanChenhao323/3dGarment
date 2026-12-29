"""Analytic checks independent of the development records."""

import pytest

torch = pytest.importorskip("torch")
from experiments.structure import train_branch_supervision as fit


def test_mass_and_gradient():
    choices = [
        [],
        [[[3, 0], [], 1], [[5, 0], [], 1], [[4, 0], [], 1], [[0, 1], [], 1]],
        [[[0], [], 1]],
        [[[4], [], 1], [[6], [], 1]],
    ]
    targets = torch.tensor([[0, j, 5, 6 + j % 2] for j in range(1, 5)])
    bank = fit.Directed(choices)
    torch.manual_seed(260)
    z = (torch.randn(4, 8, dtype=torch.float64) * 16).requires_grad_()
    value = bank.loss(z, targets)
    manual = torch.stack(
        [
            z[i, 1:5].logsumexp(0) - z[i, ids].logsumexp(0)
            for i, ids in enumerate(([1, 2], [1, 2], [3], [4]))
        ]
    ).mean()
    torch.testing.assert_close(value, manual)
    (ga,) = torch.autograd.grad(value, z)
    (gb,) = torch.autograd.grad(manual, z)
    torch.testing.assert_close(ga, gb)
    assert not ga[:, 5:].any()
    assert bank.loss(z, targets[:, 2:]) == 0


def test_branches_and_original():
    net = fit.make([3], [1])
    x = torch.randn(2, 4 * fit.reg.DIM + fit.reg.D)
    y = torch.tensor([[1], [2]])
    index = fit.Directed([[], [[[1], [], 1], [[2], [], 1]]])
    for arm in fit.ARMS:
        with torch.random.fork_rng(devices=[]):
            old = net.loss(x, y)
        net.zero_grad(set_to_none=True)
        main, aux = fit.losses(net, x, y, y, index, arm)
        assert torch.equal(main, old)
        aux.backward()
        assert (net.net.readout.weight.grad is None) == (arm == "global")
        assert (net.net.global_net[-1].weight.grad is None) == (arm != "global")
