import pytest
import torch
from train_panel_vectors import (
    Vectors,
    balance,
    integrate,
    objective,
    sizes,
    sums,
    topology,
)
from train_stitch_vertex import WIDTH


def simple():
    idx = torch.tensor([[0, 1], [3, 4], [2, 0], [6, 3]])
    return idx, topology([3, 4], idx, 7)


def test_layout():
    assert sizes([4, 4, 4, 3, 4, 4, 4, 4, 2]) == [3, 4]
    with pytest.raises(ValueError):
        sizes([4, 4, 2])
    idx, _ = simple()
    with pytest.raises(ValueError):
        topology([4, 3], idx, 7)


def test_zero_sum_and_center():
    _, top = simple()
    torch.manual_seed(12)
    d = torch.randn(7, 2, dtype=torch.double) * 60
    base = torch.randn_like(d) * 30
    v = balance(d, top)
    torch.testing.assert_close(
        sums(v, top[0], 2), torch.zeros(2, 2, dtype=torch.double)
    )
    x = integrate(v, base, top)
    torch.testing.assert_close(x[top[1]] - x, v)
    torch.testing.assert_close(sums(x, top[0], 2), sums(base, top[0], 2))
    torch.testing.assert_close(balance(v, top), v)
    d[:3] += 1
    torch.testing.assert_close(balance(d, top)[3:], v[3:])


def test_covariance_and_short_edges():
    _, top = simple()
    d = torch.tensor(
        [
            [2.0, 0.0],
            [0.0, 1.0],
            [0.0, 0.0],
            [5.0, 2.0],
            [0.0, 0.0],
            [1.0, 2.0],
            [4.0, 0.0],
        ]
    )
    rot = torch.tensor([[0.0, 1.0], [-1.0, 0.0]])
    torch.testing.assert_close(balance(d @ rot, top), balance(d, top) @ rot)
    assert torch.isfinite(balance(torch.zeros_like(d), top)).all()


def test_role_isolation_and_gradient():
    torch.manual_seed(1212)
    idx, top = simple()
    net = Vectors()
    x = torch.randn(7, WIDTH) * 0.3
    k = torch.arange(4)
    c = torch.randn(4, 4)
    r = torch.tensor([[1.0, 1.2], [1.5, 1.0]])
    f = net(x, idx, k, c, r, False, top)
    alt = net(x, idx, k, c, r.flip(1), False, top)
    z = net(x, idx, k, c, r, True, top)
    assert torch.equal(f[0], alt[0])
    torch.testing.assert_close(f[3], z[3])
    torch.testing.assert_close(z[2][:, 0] / z[2][:, 1], r[:, 0] / r[:, 1])
    objective(z, torch.zeros_like(x[:, :2]), torch.ones(2, 2), top[1])[2].backward()
    assert all(torch.isfinite(p.grad).all() for p in net.parameters())
    assert net.head[-1].weight.grad.abs().sum() > 0
