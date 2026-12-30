import torch

from experiments.structure.boundary_energy import Objective, distances, score


def test_distribution_and_gradient():
    slots = torch.tensor([0, 0, 0, 2, 2])
    pts = torch.tensor(
        [[0, 0, 0], [1, 2, 3], [1, 1, 2], [0, 0, 0], [1, 3, 2]], dtype=torch.double
    )
    d = distances(pts, slots)
    z = torch.randn(2, 5, dtype=torch.double, requires_grad=True)
    t = torch.tensor([[1, 3], [2, 4]])

    def energy(x, arm):
        p = torch.cat([block.softmax(1) for block in x.split((3, 2), 1)], 1)
        return score(p, t, d[arm])

    for arm in d:
        assert torch.autograd.gradcheck(lambda x, arm=arm: energy(x, arm), (z,))
        p = torch.cat([block.softmax(1) for block in z.split((3, 2), 1)], 1)
        expected = torch.zeros(2, dtype=z.dtype)
        for i in range(5):
            expected += p[:, i] * d[arm][i, t].sum(1)
            for j in range(5):
                expected -= 0.5 * p[:, i] * p[:, j] * d[arm][i, j]
        torch.testing.assert_close(energy(z, arm), expected)
    ranked = 0.0
    for j, k in enumerate([0, 2]):
        for h in range(1, 4):
            tail = (pts >= h).double()
            ranked += ((p[:, slots == k] @ tail[slots == k] - tail[t[:, j]]) ** 2).sum(
                1
            )
    torch.testing.assert_close(energy(z, "marginal"), ranked)


def test_equal_marginals_different_dependence():
    d = distances(
        torch.tensor([[1.0, 2, 2], [1, 2, 3], [1, 3, 2], [1, 3, 3]]), torch.zeros(4)
    )
    p = torch.tensor([[0.5, 0, 0, 0.5], [0, 0.5, 0.5, 0]])
    target = torch.tensor([[0], [0]])
    a, b = score(p, target, d["marginal"])
    assert a == b
    a, b = score(p, target, d["joint"])
    assert a < b


def test_refined_label_pooling_and_link_loss():
    keys = [("a",), ("a", "a")]
    vocab = [[(), (1, 0, 1), (1, 1, 0)], [(), ((0, 2, 0),)]]
    labels = torch.tensor([[0, 3], [1, 4], [2, 5]])
    obj = Objective(keys, vocab, [3, 3], labels, torch.tensor([0, 1, 2, 3, 4, 4]))
    assert obj.truth[1].item() == obj.truth[2].item()
    z = torch.zeros(3, 6, requires_grad=True)
    loss = obj.loss(z, torch.arange(3), "joint")
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(z.grad).all()
    assert z.grad[1, 4] < 0 < z.grad[1, 5]
