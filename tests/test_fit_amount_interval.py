import math

import pytest
import torch

from experiments.structure.fit_amount_interval import Mixer, objective


@pytest.mark.parametrize("width", [4, 6])
def test_hull_and_initialization(width):
    net = Mixer(width).double()
    x = torch.rand(20, 9, dtype=torch.float64) + 1.1
    v = net(x)
    assert (v >= x[:, :width].amin(1)).all() and (v <= x[:, :width].amax(1)).all()
    expected = (math.exp(2) * x[:, 0] + x[:, 1:width].sum(1)) / (
        math.exp(2) + width - 1
    )
    torch.testing.assert_close(v, expected)
    with torch.no_grad():
        net.net[-1].weight.normal_()
    if width == 4:
        z = net(x)
        x[:, 4:6] = 3
        torch.testing.assert_close(z, net(x))


def test_loss_scale():
    e = torch.tensor([3.0], dtype=torch.float64, requires_grad=True)
    for epoch, v in ((0, 0.1), (23, 1.0)):
        obj = objective("tolerance6", e, epoch, 24)
        assert float(obj.detach()) == pytest.approx(-math.exp(-0.5 * v * v))
        obj.backward()
        assert e.grad.item() > 0
    assert objective("mean6", e, 0, 24).detach().item() == pytest.approx(0.05)
