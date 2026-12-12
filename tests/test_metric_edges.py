import pytest

torch = pytest.importorskip("torch")
from anonymous_pattern import CLOSE, END, FREE, OPEN
from train_metric_edges import EdgeLengths, features, geometry, log_mm, mm


def test_swap_and_identity():
    x = torch.randn(10, 2, 97)
    head = EdgeLengths()
    assert torch.equal(head(x), x[:, :, 96])
    with torch.no_grad():
        head.net[-1].weight.fill_(0.2)
    assert torch.allclose(head(x).flip(1), head(x.flip(1)), atol=1e-6)
    assert torch.allclose(
        mm(log_mm(torch.tensor([20.0, 100.0, 300.0]))),
        torch.tensor([20.0, 100.0, 300.0]),
    )


def test_wrap_and_stitch():
    t = [OPEN, FREE, CLOSE, END]
    v = torch.zeros(4, 14)
    v[:3, :2] = torch.asinh(torch.tensor([[0.0, 0.0], [30.0, 0.0], [30.0, 40.0]]) / 120)
    y = geometry(t, v, torch.zeros(4, dtype=torch.long))
    assert torch.allclose(y, torch.tensor([30.0, 40.0, 50.0, 0.0]))
    z, idx = features(t, torch.zeros(4, 96), y)
    assert idx.tolist() == [[0, 2]]
    assert torch.allclose(mm(z[:, :, 96]), torch.tensor([[30.0, 50.0]]))
