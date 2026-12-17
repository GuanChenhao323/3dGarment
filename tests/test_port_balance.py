from itertools import product

import pytest
import torch
from port_balance import PortBalance

KEYS = [("A",), ("B",), ("C",), ("A", "A"), ("A", "B")]
EDGE = (0, 1, 1)
VOC = [
    [(), (1,), (1, 1), (1, 1, 1)],
    [(), (1,), (1, 1)],
    [(), (0,), (1,)],
    [(), (EDGE,)],
    [(), (EDGE,), (EDGE, EDGE), (EDGE, EDGE)],
]


def test_bound_events_and_derivatives():
    b = PortBalance(KEYS, VOC)
    y = torch.tensor([[3, 5, 8, 11, 13], [2, 6, 7, 10, 14]])
    b.validate(y)
    z = torch.randn(
        (2, 16),
        dtype=torch.double,
        generator=torch.Generator().manual_seed(41),
        requires_grad=True,
    )
    x, yhat = b.objective(z, y)
    logq = torch.cat(
        [t.log_softmax(1) for t in torch.split(z, list(map(len, VOC)), dim=1)], dim=1
    )
    combinations = list(product(*[range(len(v)) for v in VOC]))
    idx = torch.tensor(combinations) + torch.tensor([0, 4, 7, 10, 12])
    good = torch.tensor(
        [
            [a == 2 * d + min(e, 2), t == min(e, 2), c != 2]
            for a, t, c, d, e in combinations
        ]
    )
    scores = logq[:, idx].sum(-1)
    events = torch.stack([torch.logsumexp(scores[:, mask], 1) for mask in good.T], 1)
    direct = -logq.gather(1, y).sum(1)
    target = direct + 0.5 * events.sum(1)
    joint = direct + torch.logsumexp(scores[:, good.all(1)], 1)
    torch.testing.assert_close(x, direct)
    torch.testing.assert_close(yhat, target)
    torch.testing.assert_close(b.events(logq), events)
    assert ((joint <= yhat) & (yhat <= x)).all()
    torch.testing.assert_close(
        torch.autograd.grad(yhat.sum(), z)[0], torch.autograd.grad(target.sum(), z)[0]
    )
    torch.testing.assert_close(b.objective(z + 1000 * b.group, y)[1], target)


def test_bad_labels():
    b = PortBalance(KEYS, VOC)
    with pytest.raises(ValueError, match="balance"):
        b.validate(torch.tensor([[2, 5, 8, 11, 13]]))
    with pytest.raises(ValueError, match="group"):
        b.validate(torch.tensor([[2, 5, 8, 11, 10]]))


def test_absent_no_incident_edges():
    b = PortBalance([("A",)], [[(), (1,)]])
    z = torch.tensor([[100.0, 200.0]])
    x, v = b.objective(z, torch.tensor([[0]]))
    torch.testing.assert_close(x, torch.tensor([100.0]))
    torch.testing.assert_close(v, torch.tensor([50.0]))


def test_shared_triangle_multi_layer():
    # Three constraints share link variables in a cycle. Each panel has degree 0, 1 or 2.
    keys = [("A",), ("B",), ("C",), ("A", "B"), ("A", "C"), ("B", "C")]
    b = PortBalance(keys, [[(), (1,), (1, 1)]] * 3 + [[(), (EDGE,)]] * 3)
    z = torch.linspace(-3.0, 4.0, 30, dtype=torch.double).reshape(2, -1)
    y = torch.tensor([[0, 3, 6, 9, 11, 13], [2, 5, 8, 10, 12, 14]])
    b.validate(y)
    q = torch.cat([v.softmax(1) for v in z.split([3, 3, 3, 2, 2, 2], 1)], 1)
    prob = z.new_zeros((2, 3))
    joint = z.new_zeros((2,))
    for a, c, d, e, f, g in product(
        range(3), range(3), range(3), range(2), range(2), range(2)
    ):
        w = q[:, [a, 3 + c, 6 + d, 9 + e, 11 + f, 13 + g]].prod(1)
        mask = torch.tensor([a == e + f, c == e + g, d == f + g])
        prob += w[:, None] * mask
        if mask.all():
            joint += w
    torch.testing.assert_close(b.events(q.log()).exp(), prob)
    independent, loss = b.objective(z, y)
    assert torch.all(loss >= independent + joint.log())
