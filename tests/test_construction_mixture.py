import math
from types import SimpleNamespace

import torch

from experiments.structure import construction_mixture as mix


def test_dependency():
    p = torch.tensor(
        [[[0.9, 0.9], [0.9, 0.1]], [[0.1, 0.1], [0.1, 0.9]]], dtype=torch.double
    ).log()
    torch.testing.assert_close(
        mix.likelihood(p, "shared").exp(), p.new_tensor([0.41, 0.09])
    )
    torch.testing.assert_close(
        mix.likelihood(p, "independent").exp(), p.new_tensor([0.25, 0.25])
    )
    for mode in mix.ARMS:
        torch.testing.assert_close(
            mix.likelihood(p, mode), mix.likelihood(p.flip(0), mode)
        )


def test_structure_cannot_read_individual_types():
    idx = torch.arange(1)
    x = torch.tensor([[0.0, 0.0, 0.0, math.log(2.0), 0.0]], requires_grad=True)
    labels = {"marginal": torch.tensor([[1, 3]])}
    net = SimpleNamespace(
        group=torch.tensor([0, 0, 0, 1, 1]),
        net=lambda x: x,
        contrast=torch.zeros(5, requires_grad=True),
    )
    parent = torch.tensor([0, 1, 1, 2, 3])
    value = mix.loss(net, x, labels, idx, "structure", parent, 4)
    torch.testing.assert_close(value, x.new_tensor(-math.log(2 / 9)))
    value.backward()
    assert torch.isfinite(x.grad).all()
    labels["typed"] = torch.tensor([[2, 4]])
    for arm in ("shared", "independent"):
        torch.testing.assert_close(
            mix.loss(net, x, labels, idx, arm, parent, 4),
            x.new_tensor(-math.log(1 / 9)),
        )


def test_contrast_and_shift():
    p = torch.tensor([0, 1, 2, 3, 3])
    d = mix.initial([("a",), ("a", "a")], [[[], [0, 1]], [[], [1, 2, 3, 4, 5]]], p)
    torch.testing.assert_close(d, torch.tensor([0.0, 0.4, 0.0, 0.6, 0.6]))
    g = torch.tensor([0, 0, 1, 1, 1])
    x = torch.tensor([[99.0, 101.0, -7.0, 2.0, 2.0]])
    q = mix.distributions(x, d, g, 2)
    torch.testing.assert_close(
        q,
        mix.distributions(x - torch.tensor([98.0, 98.0, 2.0, 2.0, 2.0]), d, g, 2),
        atol=1e-5,
        rtol=1e-5,
    )
    for w in (q[:, :, :2], q[:, :, 2:]):
        torch.testing.assert_close(w.exp().sum(2), torch.ones(2, 1))
