import torch

from experiments.structure import profile_balance as bal


def test_weighted_gradient():
    keys = [("a",), ("b",), ("a", "b"), ("a", "a")]
    vocab = [
        [(), (1, 0, 0), (1, 1, 0)],
        [(), (1, 0, 0), (0, 0, 0)],
        [(), ((0, 0, 0),)],
        [(), ((0, 1, 0),)],
    ]
    width = list(map(len, vocab))
    labels = torch.tensor([[1, 4, 7, 8]] * 4 + [[2, 5, 6, 9]])
    parent = torch.arange(sum(width))
    o = bal.Objective(keys, vocab, width, labels, parent)
    j = bal.energy.Objective(keys, vocab, width, labels, parent)
    assert o.rows == [(1, 1)] * 4 + [(0, 2)]
    assert torch.allclose(
        o.weight["rare"], torch.tensor([5 / 6] * 4 + [5 / 3], dtype=torch.float64)
    )
    idx = torch.tensor([4, 0, 3])
    z = torch.linspace(-2, 3, 30, dtype=torch.float64).reshape(3, 10).requires_grad_()
    for k in bal.ARMS:
        actual = o.loss(z, idx, k)
        expected = torch.stack(
            [
                j.loss(z[i : i + 1], idx[i : i + 1], "joint") * o.weight[k][t]
                for i, t in enumerate(idx)
            ]
        ).mean()
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            torch.autograd.grad(actual, z)[0], torch.autograd.grad(expected, z)[0]
        )
