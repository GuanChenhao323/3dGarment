from itertools import product

import pytest
import torch

from experiments.structure import degree_count_loss as loss


def test_polynomial_gradient_matches_enumeration():
    for n in (1, 2, 3, 5, 7):
        p = torch.linspace(0, 1, n, dtype=torch.double, requires_grad=True)
        v = loss.distribution(p)
        rows = torch.tensor(list(product((0, 1), repeat=n)))
        prob = torch.where(rows.bool(), p, 1 - p).prod(1)
        brute = torch.zeros_like(v).scatter_add_(0, rows.sum(1), prob)
        torch.testing.assert_close(v, brute)
        q = loss.ranked(p, torch.tensor(n // 2))
        target = (
            (brute.cumsum(0)[:-1] - (torch.arange(n) >= n // 2).double()).square().sum()
        )
        torch.testing.assert_close(q, target)
        torch.testing.assert_close(
            torch.autograd.grad(q, p)[0], torch.autograd.grad(target, p)[0]
        )


def test_loops_refinements_and_coverage():
    keys = [("x",), ("x", "x"), ("y",)]
    vocab = [[(), (1, 1, 0)], [(), ((0, 1, 1),)], [(), (0, 0, 0)]]
    width = [3, 2, 2]
    y = torch.tensor([[1, 4, 6], [0, 3, 5]])
    parent = torch.tensor([0, 1, 1, 2, 3, 4, 5])
    obj = loss.Objective(keys, vocab, width, y, parent)
    assert obj.degree.tolist() == [[2, 0], [-1, -1]]
    z = torch.zeros(2, 7, requires_grad=True)
    p = obj.probabilities(z, loss.pool(z, obj.group, 3))
    torch.testing.assert_close(
        p[0], torch.tensor([[2 / 3, 2 / 3, 2 / 3], [0.5, 0.0, 0.0]])
    )
    for arm in loss.ARMS:
        t = obj.loss(z, [0, 1], arm)
        assert torch.autograd.grad(t, z)[0].isfinite().all()
    with pytest.raises(ValueError):
        loss.Objective(keys, vocab, width, torch.tensor([[1, 3, 5]]), parent)


def test_ranked_ignores_slot_order():
    p = torch.tensor([[0.0, 1.0, 1.0, 0.0]])
    torch.testing.assert_close(loss.ranked(p, torch.tensor([0])), torch.tensor([2.0]))
    assert not loss.ranked(p.flip(1), torch.tensor([2])).item()
