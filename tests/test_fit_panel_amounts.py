"""Check grouping by ordered panels and the training weights."""

import torch

from experiments.structure import fit_panel_amounts as m


def test_roles():
    seams = [(("a", i), ("b", j), 0) for i, j in enumerate([3, 2, 1, 0])]
    seams.append((("b", 4), ("a", 4), 0))
    assert m.groups(seams, [1, 2, 0, 1, 2]).tolist() == [0, 1, 0, 0]
    assert m.groups(seams, [0] * 5).numel() == 0


def test_boundaries_and_gradient():
    idx, owners, pairs = m.batch(
        torch.tensor([1, 0]), torch.tensor([0, 2, 5]), torch.tensor([0, 0, 0, 1, 0])
    )
    assert idx.tolist() == [2, 3, 4, 0, 1] and owners.tolist() == [0, 0, 0, 1, 1]
    x = torch.arange(5.0).requires_grad_()
    y = m.pool(x[idx, None], pairs)
    assert y.flatten().tolist() == [3.0, 3.0, 3.0, 0.5, 0.5]
    y.sum().backward()
    assert x.grad.tolist() == [1.0] * 5


def test_equal_design_weights():
    z = torch.tensor([[1.0, -2.0], [1.0, -2.0], [-2.0, 1.0]])
    labels = torch.tensor([[1.0, 0.0]] * 3)
    loss = m.average(z, labels, torch.tensor([0, 0, 1]), 2)
    assert torch.allclose(loss, -z[1:].log_softmax(-1)[:, 0].mean())


def test_shared_logits():
    net = m.Correction()
    x = torch.rand(4, 64)
    y = torch.rand(4, m.feed.K)
    img = torch.rand(1, 1440)
    owner = torch.zeros(4, dtype=torch.long)
    assert torch.equal(net(x, y, img, owner), y)
    shared = net(x, y, img, owner, torch.tensor([0, 1, 2, 0]))
    assert torch.equal(shared[0], shared[3])
    assert torch.equal(shared[1:3], y[1:3])
