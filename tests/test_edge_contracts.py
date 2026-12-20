import pytest
import torch

from experiments.structure.edge_contracts import Contracts, Planner, endpoints


def sample():
    return Contracts(
        {
            "keys": [["p"], ["p", "q"]],
            "vocab": [[[], [1]], [[], [[0, 1, 2]]]],
            "parent": [0, 1, 2, 3, 3],
            "bank": [[], [], [], [[[1], [0.1], 1], [[0], [0.0], 1]]],
        }
    )


def test_orientation_and_loop():
    assert list(endpoints(("p", "p"), [(0, 2, 3), (3, 4, 1)], [5, 0])) == [
        (("p", 0), 6),
        (("p", 2), 5),
        (("p", 3), 0),
        (("p", 4), 0),
    ]
    with pytest.raises(ValueError):
        list(endpoints(("a", "a"), [(0, 0, 1)], [0]))


def test_contract_evidence_and_labels():
    c = sample()
    t = torch.tensor([[1, 3], [1, 4], [0, 2]])
    y, stats = c.labels({"typed": t, "shuffled": t[[1, 0, 2]]})
    assert stats == {"active": 4, "changed": 4, "addresses": 2}
    assert y["coupled"].tolist() == [[2, 1], [0, 0], [-1, -1]]
    logits = torch.arange(14, dtype=torch.float64, requires_grad=True)
    p = logits.view(2, 7).log_softmax(1)
    l, a = c.terms(p.reshape(1, -1))
    assert torch.allclose(l[0, 3], p[0, 2] + p[1, 1])
    assert torch.allclose(
        a[0, 3].exp(), p[0, 2].exp() * p[1, 1].exp() + p[0, 0].exp() * p[1, 0].exp()
    )
    assert torch.equal(a[0, :3], torch.zeros(3))
    a.sum().backward()
    assert torch.isfinite(logits.grad).all() and logits.grad.abs().sum() > 0


def test_coupling_penalizes_uncertainty():
    c = sample()
    net = Planner(5, c).eval()
    x = torch.zeros(1, 5)
    y = torch.tensor([[1, 3]])
    r = torch.tensor([[2, 1]])
    assert net.loss(x, y, r, True) > net.loss(x, y, r, False)
    net.loss(x, y, r, True).backward()
    assert all(torch.isfinite(p.grad).all() for p in net.parameters())
