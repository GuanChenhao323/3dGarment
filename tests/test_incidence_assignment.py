"""Exact and differential checks independent of study files and learned weights."""

from itertools import permutations

import numpy as np
import torch
from curve_assignment_loss import auxiliary, best, choices, sample, select
from train_panel_vectors import topology


def test_joint_permutation_invariance():
    rng = np.random.default_rng(234)
    for n in range(1, 7):
        for _ in range(6):
            adjacency = np.tril(rng.integers(3, size=(n, n)))
            links = tuple(
                (j, i)
                for i in range(n)
                for j in range(i + 1)
                for _ in range(adjacency[i, j])
            )
            plan = choices((n, links))
            c = rng.random((n, n))
            p = best(c, plan)
            a = adjacency + np.tril(adjacency, -1).T
            options = [
                q for q in permutations(range(n)) if np.array_equal(a[np.ix_(q, q)], a)
            ]
            assert tuple(p) in options
            value = min(c[np.arange(n), q].sum() for q in options)
            np.testing.assert_allclose(c[np.arange(n), p].sum(), value)


def test_disconnected_panel_symmetries():
    plan = choices((6, ((0, 1), (1, 2), (3, 4), (4, 5))))
    q = np.array([5, 4, 3, 0, 1, 2])
    c = np.ones((6, 6))
    c[np.arange(6), q] = 0
    np.testing.assert_array_equal(best(c, plan), q)
    # The lowest assignment may break incidence even while preserving degrees.
    c[np.arange(6), [5, 1, 3, 0, 4, 2]] = -1
    assert c[np.arange(6), best(c, plan)].sum() > -6


def test_batch_gradient_does_not_mix_designs():
    torch.manual_seed(25)
    z = torch.randn(7, 10, 2, dtype=torch.double)
    x = z[[1, 0, 2, 4, 3, 5, 6]].clone().requires_grad_()
    plans = [choices((3, ((0, 1), (1, 2)))), choices((4, ((0, 1), (0, 2), (0, 3))))]
    pairs, _, num, total = select(x.detach().numpy(), z.numpy(), plans)
    assert num == 2 and total > 0
    assert all((i < 3) == (j < 3) for i, j in pairs)
    _, gap, _ = auxiliary(x, z, plans)
    g = torch.autograd.grad(gap, x)[0]
    for a, b, k in [(0, 3, 0), (3, 7, 1)]:
        single = x[a:b].detach().clone().requires_grad_()
        _, loss, _ = auxiliary(single, z[a:b], [plans[k]])
        sg = torch.autograd.grad(loss, single)[0]
        torch.testing.assert_close(sg * (b - a), g[a:b] * len(z))


def test_panel_sampling_removes_batch_translation():
    # A small panel follows a long one in the flattened vertex array.
    first = torch.tensor(
        [[0.0, 0.0], [2000.0, 3.0], [1100.0, 2000.0]], dtype=torch.double
    )
    second = torch.tensor(
        [[1.0, 2.0], [9.0, 4.0], [3.0, 8.0], [-1.0, 5.0]], dtype=torch.double
    )

    def samples(x, sizes):
        return sample(
            x,
            topology(sizes, torch.empty(0, 2, dtype=torch.long), len(x)),
            torch.zeros(len(x), dtype=torch.long),
            x.new_zeros((len(x), 4)),
        )

    xy = torch.cat((first, second)).requires_grad_()
    got = samples(xy, [3, 4])[1]
    torch.testing.assert_close(got, samples(second, [4])[0], atol=1e-9, rtol=1e-9)
    grad = torch.autograd.grad(got.square().sum(), xy)[0]
    torch.testing.assert_close(grad[:3], torch.zeros_like(first), atol=1e-8, rtol=1e-8)
