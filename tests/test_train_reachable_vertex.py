import numpy as np
import pytest
import torch
from train_reachable_vertex import lengths, remaining

from sewable.check.seamline import seam_line_residual
from sewable.gen.schema import _decode_edge


def test_curve_gradients():
    d = torch.tensor([[80.0, 20.0]] * 5, requires_grad=True)
    c = torch.tensor([[10.0, 5.0, -14.0, 9.0]] * 4 + [[63.0, 0.0, 0.0, 0.0]])
    vals = lengths(d, torch.tensor([0, 1, 2, 3, 3]), c)
    for i, tok in enumerate(
        [
            ["line"],
            ["quad", [10.0, 5.0]],
            ["cubic", [10.0, 5.0], [-14.0, 9.0]],
            ["arc", 10.0],
            ["arc", 63.0],
        ]
    ):
        assert vals[i].item() == pytest.approx(
            _decode_edge(tok, np.zeros(2), np.array([80.0, 20.0])).length(), abs=0.002
        )
    vals.sum().backward()
    assert d.grad.isfinite().all()


def test_direction_and_budget():
    length = torch.tensor([[180.0, 100.0]] * 5, requires_grad=True)
    span = length.detach()
    label = torch.tensor(
        [
            [0.0, 0.0],
            [1.0, np.log(1.1)],
            [2.0, np.log(1.1)],
            [3.0, np.log(1.5)],
            [4.0, np.log(1.5)],
        ],
        dtype=torch.float32,
    )
    expected = []
    for k, a, b, r in [
        ("seam_equal", 180, 100, None),
        ("ease", 180, 100, 0.1),
        ("ease", 100, 180, 0.1),
        ("gather", 180, 100, 1.5),
        ("gather", 100, 180, 1.5),
    ]:
        expected.append(max(0.0, seam_line_residual(k, a, b, r) - 3))
    z = remaining(length, span, label, 0.0)
    assert np.allclose(z.detach(), expected)
    v = remaining(length, span, label, 10.0)
    assert torch.all(v <= z) and v[0] == 37 and v[3] == 0
    v.sum().backward()
    assert length.grad.isfinite().all()
