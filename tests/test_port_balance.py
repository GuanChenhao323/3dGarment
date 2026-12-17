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
