import torch

from experiments.structure import fit_garment_curve as m


def test_identity_and_boundaries():
    z = m.knots(torch.zeros(129, 9))
    b = torch.arange(129)
    assert torch.equal(m.sample(z, b), b / 128)
    points = m.knots(torch.randn(1, 9).expand(129, -1))
    assert torch.all(m.sample(points, b).diff() >= 0)
    assert m.sample(points, b)[-1] == points[-1, -1]


def test_information_and_pooling():
    net = m.Response()
    torch.nn.init.normal_(net.curve[-1].weight)
    x = torch.randn(2, 1440)
    h = torch.randn(4, 64)
    owner = torch.tensor([0, 0, 0, 1])
    y = net("garment", h, x, owner)
    assert torch.equal(y[0], y[2]) and not torch.equal(y[0], y[3])
    assert torch.equal(net("hidden", h, x, owner), net("hidden", h, -x, owner))
    assert not torch.equal(y, net("edge", h, x, owner))
    assert torch.equal(y, net("shuffle", h, x, owner))


def test_gradients():
    raw = torch.zeros((4, 9), requires_grad=True)
    m.sample(m.knots(raw), torch.tensor([0, 13, 64, 128])).sum().backward()
    assert torch.isfinite(raw.grad).all()
    assert raw.grad[-1].min() > 0
