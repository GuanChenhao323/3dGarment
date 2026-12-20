import torch

from experiments.structure.join_counts import Contact, labels


def test_positive_only_count_supervision():
    m, t = labels(
        [("x",), ("x", "y"), ("x", "x")],
        [[(), (1, 1, 1)], [(), (3,), (3, 5)], [(), (4,)]],
        torch.tensor([[0, 2, 5], [1, 3, 6], [1, 4, 5]]),
    )
    assert t.tolist() == [[0, 0], [1, 1], [2, 0]]
    c = Contact(m)
    z = torch.zeros(3, c.width, requires_grad=True)
    loss = c.loss(z, t)
    assert torch.isclose(loss, torch.log(torch.tensor(2.0)) * 8 / 3)
    loss.backward()
    assert torch.equal(z.grad[0, 2:], torch.zeros(3))
    assert torch.equal(z.grad[:, 4], torch.zeros(3))
    assert z.grad[1, 2] < 0 and z.grad[2, 2] > 0
    assert m[0][1:] == [[1, 2], [1, 1]]
