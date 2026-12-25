import pytest
import torch

from experiments.structure import fit_action_consequence as m
from sewable.check.seamline import seam_line_residual


def test_alternatives_against_checker():
    code = torch.arange(5)
    ratio = torch.tensor([1.0, 1.08, 1.08, 1.25, 1.25], dtype=torch.double)
    length = torch.full((5,), 270.0, dtype=torch.double)
    z = m.residual(
        length, torch.tensor([[1.25, 1.7]] * 5, dtype=torch.double), code, ratio
    )
    for i in range(5):
        for j, (a, b) in enumerate(((135.0, 135.0), (150.0, 120.0), (100.0, 170.0))):
            if i in (2, 4):
                a, b = b, a
            kind = ["seam_equal", "ease", "ease", "gather", "gather"][i]
            val = float(ratio[i]) - (1 if kind == "ease" else 0)
            assert float(z[i, j]) == pytest.approx(
                seam_line_residual(kind, a, b, val), abs=1e-9
            )


def test_zero_excess_and_tolerance():
    h = torch.tensor([[3.0, 6.0, 0.0], [7.0, 9.0, 12.0]])
    got = m.costs(h, torch.tensor([0, 3]))
    assert got[0].tolist() == [0.0, 0.5, 0.0]
    assert got[1, 0] == got[1, 1] == 0 and float(got[1, 2]) == pytest.approx(
        1 / 12, abs=1e-6
    )


def test_exchangeability():
    x = torch.arange(60).reshape(20, 3)
    c = torch.arange(20) % 5
    a = m.shuffle(x, c)
    assert not torch.equal(a, x) and torch.equal(a, m.shuffle(x, c))
    for i in range(5):
        assert sorted(a[c == i].tolist()) == sorted(x[c == i].tolist())


def test_equal_garment_contribution():
    z = torch.zeros((3, 3), requires_grad=True)
    c = torch.tensor([[0, 0, 0], [0, 0, 0], [0, 1, 1]], dtype=torch.float)
    loss = m.penalty(z, c, torch.tensor([0, 0, 1]), 2)
    assert float(loss.detach()) == pytest.approx(1 / 3)
    loss.backward()
    assert z.grad[2, 0] < 0 and z.grad[2, 1] > 0
