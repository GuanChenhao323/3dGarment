import pytest
import torch
from train_aligned_quotas import Slots
from train_mask_degrees import Objective

KEYS = [("a",), ("b",), ("a", "b")]
VOCAB = [[(), (0, 0), (1, 0), (0, 1), (1, 1)], [(), (1,), (0, 1)], [(), ((0, 0, 1),)]]


@pytest.mark.parametrize("arm", ["joint", "weight", "degree"])
def test_loss_and_derivative(arm):
    obj = Objective(KEYS, VOCAB)
    net = Slots(4, VOCAB)
    z = (
        torch.linspace(-5000.0, 5000.0, 40, dtype=torch.float64)
        .reshape(4, 10)
        .requires_grad_()
    )
    y = torch.tensor([[0, 5, 8], [1, 6, 9], [2, 7, 9], [4, 6, 8]])
    actual = obj(z, net.group, y, arm)
    losses = []
    for row, t in zip(z, y, strict=True):
        f = [
            row[a:b].logsumexp(0) - row[j]
            for a, b, j in zip([0, 5, 8], [5, 8, 10], t, strict=True)
        ]
        if arm == "degree":
            a = [[0], [1], [2, 3], [2, 3], [4]][t[0]]
            b = [5] if t[1] == 5 else [6, 7]
            f.extend(
                [
                    row[:5].logsumexp(0) - row[a].logsumexp(0),
                    row[5:8].logsumexp(0) - row[b].logsumexp(0),
                ]
            )
        elif arm == "weight":
            f.extend(f[:2])
        losses.append(sum(f))
    expected = torch.stack(losses).mean()
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual, z)[0], torch.autograd.grad(expected, z)[0]
    )


def test_no_change_to_base_loss():
    net = Slots(4, VOCAB).eval()
    x = torch.randn(3, 4)
    y = torch.tensor([[0, 5, 9], [1, 6, 9], [3, 7, 8]])
    assert torch.equal(
        net.loss(x, y), Objective(KEYS, VOCAB)(net.net(x), net.group, y, "joint")
    )
