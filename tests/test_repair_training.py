import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from anonymous_pattern import CLOSE, END, FREE, NEXT, OPEN, shape
from repair_training import (
    ARMS,
    VertexHead,
    intervals,
    irreducible,
    lengths,
    links,
    loss,
)

from sewable.check.seamline import seam_line_residual
from sewable.gen.schema import _decode_edge


def graph(side=0):
    return torch.from_numpy(
        links([OPEN + side * 2, FREE, FREE, NEXT, CLOSE, FREE, FREE, END])
    )


def test_links():
    g = links([OPEN + 3, OPEN, FREE, NEXT, CLOSE + 1, FREE, CLOSE, END])
    assert g.tolist() == [
        [2, 1, 3, 1],
        [0, 2, 5, 0],
        [1, 0, 2, -1],
        [5, 4, 0, -1],
        [3, 5, 4, -1],
        [4, 3, 1, -1],
    ]
    with pytest.raises(ValueError):
        links([FREE, FREE, CLOSE, END])


def test_lengths():
    k = torch.tensor([0, 1, 2, 3, 3, 3, 3])
    d = torch.tensor([[80.0, -60.0]] * len(k), dtype=torch.float64, requires_grad=True)
    p = torch.tensor(
        [[a, -31.0, -29.0, 22.0] for a in (0, 46, 17, 0, 0.003, -20, 135)],
        dtype=d.dtype,
    )
    target = [
        _decode_edge(
            shape(int(t), np.r_[0, 0, v.numpy()]), np.zeros(2), u.detach().numpy()
        ).length()
        for t, v, u in zip(k, p, d, strict=True)
    ]
    np.testing.assert_allclose(lengths(d, p, k).detach().numpy(), target, atol=1e-7)
    assert torch.autograd.gradcheck(lambda x: lengths(x, p, k), d)


@pytest.mark.parametrize("side", [0, 1])
@pytest.mark.parametrize("c", range(5))
def test_direction(side, c):
    v = torch.tensor([85.0, 60.0, 200.0, 130.0, 80.0, 45.0], dtype=torch.float64)
    labels = torch.zeros(6, 2, dtype=v.dtype)
    labels[0] = torch.tensor([c, math.log(1.4)], dtype=v.dtype)
    a, b = (85.0, 130.0) if side == 0 else (130.0, 85.0)
    if c in (2, 4):
        a, b = b, a
    kind, r = [
        ("plain", 0),
        ("ease", 0.4),
        ("ease", 0.4),
        ("gather", 1.4),
        ("gather", 1.4),
    ][c]
    assert irreducible(v, v, graph(side), labels).item() == pytest.approx(
        seam_line_residual(kind, a, b, r)
    )


def test_intervals():
    xy = torch.tensor(
        [[0.0, 0.0], [80.0, 60.0], [0.0, 40.0], [0.0, 0.0], [60.0, 0.0], [0.0, 30.0]]
    )
    k = torch.zeros(6, dtype=torch.long)
    p = torch.zeros(6, 4)
    lo, hi = intervals(xy, p, k, graph(), 10.0)
    assert lo[0].item() == pytest.approx(math.hypot(60, 60))
    assert hi[0].item() == pytest.approx(math.hypot(100, 60))
    assert (lo[3], hi[3]) == (40, 80)
    k[2] = 3
    p[2, 0] = 10
    lo, hi = intervals(xy, p, k, graph(), 10.0)
    assert lo[2] == hi[2]
    assert hi[0].item() == pytest.approx(math.hypot(90, 60))


def test_train():
    h = torch.randn(6, 96)
    g = graph()
    y = torch.tensor(
        [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 0.0], [0.3, 0.0], [0.0, 0.1]]
    )
    program = torch.zeros(6, 2)
    measured = program.clone()
    measured[0] = torch.tensor([3.0, math.log(math.sinh(1) / math.sinh(0.3))])
    head = VertexHead()
    assert torch.equal(head(h, g, y), y)
    penalties = []
    for arm in ARMS:
        value, parts = loss(
            head,
            arm,
            h,
            g,
            y,
            torch.zeros(6, 4),
            torch.zeros(6, dtype=torch.long),
            y,
            program,
            measured,
        )
        penalties.append(parts[1].item())
        head.zero_grad()
        value.backward()
        assert all(torch.isfinite(p.grad).all() for p in head.parameters())
    assert penalties[1] > penalties[3] > penalties[2] == penalties[0] == 0
    assert head.vertex[-1].weight.grad.abs().sum() > 0
