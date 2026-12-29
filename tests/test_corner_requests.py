import pytest
import torch

from experiments.structure import corner_requests as c


def test_projection():
    x = torch.tensor(
        [[70.0, 110.0], [98.0, 100.0], [125.0, 100.0], [150.0, 80.0], [105.0, 100.0]],
        requires_grad=True,
    )
    r = c.labels(
        [0, ["ease", 0, 0.1], ["ease", 0, 0.1], ["gather", 0, 2.0], ["ease", 0, 0.1]]
    )
    y = c.allocate(x, r)
    assert torch.allclose(
        y,
        torch.tensor(
            [
                [90.0, 90.0],
                [99.0, 99.0],
                [1.1 * 237.5 / 2.21, 237.5 / 2.21],
                [152.0, 76.0],
                [105.0, 100.0],
            ]
        ),
    )
    rev = c.labels(
        [0, ["ease", 1, 0.1], ["ease", 1, 0.1], ["gather", 1, 2.0], ["ease", 1, 0.1]]
    )
    assert torch.allclose(y, c.allocate(x.flip(1), rev).flip(1))
    y.sum().backward()
    assert torch.isfinite(x.grad).all()
    with pytest.raises(ValueError):
        c.labels([["ease", 0, -0.1]])


def test_shared_corner_and_reversal():
    x = torch.zeros(6, 156)
    x[:, 96] = torch.tensor([0.0, 1.0, 2.0, 0.0, 2.0, 5.0]).asinh()
    idx = torch.tensor([[0, 1], [3, 4], [1, 2], [4, 5]])
    k = torch.zeros(4, dtype=torch.long)
    ctrl = torch.zeros(4, 4)
    r = c.labels([["gather", 1, 2.0], 0])
    m = c.features(x, idx, k, ctrl, r)
    assert torch.allclose(m[1, 120:127], m[0, 149:])
    assert m[1, 124] == 1 and m[1, 125] < 0 and m[1, 149] == 1
    assert m[1, 155].item() == pytest.approx(1.0)
    assert m[4, 123] == 1 and m[4, 125] > 0 and m[4, 155].item() == pytest.approx(-1.0)
    assert not m[0, 120:127].any() and not m[2, 149:].any()
    assert torch.allclose(
        m, c.features(x, idx[[1, 0, 3, 2]], k, ctrl, c.labels([["gather", 0, 2.0], 0]))
    )
    t = c.base.topology([3, 3], idx, 6)
    for mode in ("signal", "coupled", "late"):
        model = c.base.Vectors()
        out = c.predict(model, x, idx, k, ctrl, r, t, mode)
        out[0].square().sum().backward()
        assert all(torch.isfinite(v.grad).all() for v in model.parameters())
