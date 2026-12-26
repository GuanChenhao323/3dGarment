import torch

from experiments.structure import train_height_controls as m


def test_marginal_ignores_refinement_order():
    net = m.make([3, 2], [0, 1]).eval()
    x = torch.randn(2, m.reg.DIM * 4 + m.reg.D)
    y = torch.tensor([[0, 2], [1, 3]])
    z = net.net(x)
    parent = torch.tensor([0, 0, 1, 2, 3])
    loss = m.objective("marginal", net, x, y, parent, 4)
    explicit = torch.stack([z[:, :2].logsumexp(1), z[:, 2], z[:, 3], z[:, 4]], 1)
    expected = sum(
        torch.nn.functional.cross_entropy(explicit[:, a : a + 2], y[:, a // 2] - a)
        for a in (0, 2)
    )
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert net.net.readout.weight.grad.abs().sum() > 0


def test_direct_has_one_output_per_structural_label():
    net = m.make([2, 2], [1, 3]).eval()
    x = torch.randn(3, m.reg.DIM * 4 + m.reg.D)
    y = torch.tensor([[1, 3], [0, 2], [0, 3]])
    z = net.net(x)
    assert z.shape == (3, 4)
    expected = sum(
        torch.nn.functional.cross_entropy(z[:, a : a + 2], y[:, a // 2] - a)
        for a in (0, 2)
    )
    torch.testing.assert_close(m.objective("direct", net, x, y), expected)
