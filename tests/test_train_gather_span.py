import pytest
import torch
from train_gather_span import extra, spans


def test_span_invariance_and_support():
    y = (
        torch.tensor([[0.0, 0.0], [30.0, 40.0], [0.0, 0.0], [30.0, 0.0]]) / 120
    ).asinh()
    idx = torch.tensor([[0, 1], [2, 3]])
    t = spans(y, idx)
    torch.testing.assert_close(t, torch.tensor([[50.0, 30.0]]))
    pred = y.clone().requires_grad_()
    label = torch.tensor([[3.0, 0.0]])
    assert extra("contrast", pred, idx, label, t + 10).item() == pytest.approx(
        0, abs=1e-8
    )
    assert extra("span", pred, idx, label, t + 10) > 0
    for arm in ("span", "contrast"):
        u = extra(arm, pred, idx, label, t + torch.tensor([[20.0, -5.0]]))
        v = extra(
            arm,
            pred,
            idx.flip(0),
            torch.tensor([[4.0, 0.0]]),
            t.flip(1) + torch.tensor([[-5.0, 20.0]]),
        )
        torch.testing.assert_close(u, v)
        g = torch.autograd.grad(u, pred)[0]
        assert g[1, 0] < 0 and g[3, 0] > 0
        z = extra(arm, pred, idx, label * 0, t + 100)
        assert not torch.autograd.grad(z, pred)[0].any()
