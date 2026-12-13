import torch
from train_closed_lengths import Closed, close, factors, objective, project
from train_stitch_vertex import WIDTH


def test_projection():
    size = torch.tensor([[120.0, 90.0], [110.0, 100.0], [90.0, 160.0]])
    r = torch.tensor([[1.5, 1.0], [1.0, 1.0], [1.0, 1.6]])
    z = project(size, r)
    torch.testing.assert_close(z[:, 0] / z[:, 1], r[:, 0] / r[:, 1])
    torch.testing.assert_close(project(size.flip(1), r.flip(1)), z.flip(1))
    torch.testing.assert_close(
        ((z - size) * r).sum(1), torch.zeros(3), atol=2e-5, rtol=0
    )


def test_shared_vertex_cap():
    x = torch.tensor([[0.0, 0.0], [30.0, 0.0], [60.0, 0.0], [10.0, 20.0]])
    idx = torch.tensor([[0, 1], [1, 2]])
    before = torch.tensor([[30.0, 30.0]])
    y = close(x, idx, before, torch.tensor([[100.0, 100.0]]))
    torch.testing.assert_close(
        y, torch.tensor([[-10.0, 0.0], [30.0, 0.0], [70.0, 0.0], [10.0, 20.0]])
    )
    torch.testing.assert_close(close(x, idx, before, before), x)


def test_factors():
    cls = torch.eye(5)
    v = factors(cls, torch.tensor([[0.0, 0.0]] * 4 + [[0.0, 0.5]]))
    torch.testing.assert_close(v[:3], torch.ones(3, 2))
    torch.testing.assert_close(v[3], torch.tensor([1.1, 1.0]))
    torch.testing.assert_close(
        v[4], torch.tensor([1.0, 0.5]).exp().index_fill(0, torch.tensor([0]), 1.0)
    )


def test_actual_curve_gradient_and_free_invariance():
    torch.manual_seed(2)
    x = torch.randn(7, WIDTH) * 0.2
    idx = torch.tensor([[0, 1], [2, 3], [3, 4], [5, 6]])
    k = torch.arange(4)
    c = torch.randn(4, 4) * 4
    r = torch.tensor([[1.1, 1.0], [1.0, 1.4]])
    model = Closed()
    a = model(x, idx, k, c, r, False)
    b = model(x, idx, k, c, r.flip(1), False)
    for u, v in zip(a, b, strict=True):
        torch.testing.assert_close(u, v)
    z = model(x, idx, k, c, r, True)
    assert (z[0] - z[1]).abs().sum(1).max() <= 10.0001
    objective(z, torch.zeros_like(z[0]), torch.ones_like(r) * 50)[2].backward()
    for p in model.parameters():
        assert torch.isfinite(p.grad).all()
    assert model.head[-1].weight.grad.abs().sum() > 0
