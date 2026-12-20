import numpy as np
import pytest
import torch

from experiments.structure.atomic_edges import Edges, Vocabulary, compile_row


def small():
    return Vocabulary(
        {
            "slots": [["p", 0, 4]],
            "bank": [
                [["p", "p", 0, 1, 1], [[0, 0.0, 1], [1, 0.1, 1]]],
                [["p", "p", 0, 3, 0], [[2, 0.2, 1]]],
            ],
        }
    )


def test_prefix_and_endpoint_use():
    c = small()
    assert compile_row(c.slots, np.array([2, 2, 1, 0]), c.atoms[:1])[0][("p",)] == (
        1,
        1,
        0,
    )
    for v in [[2, 2, 0, 1], [2, 2, 0, 0], [2, 2, 2, 0], [2, 1, 1, 1]]:
        with pytest.raises(ValueError):
            compile_row(c.slots, np.array(v), c.atoms[:1])
    with pytest.raises(ValueError):
        compile_row(c.slots, np.array([2, 2, 1, 2]), c.atoms)


def test_pair_score_is_geometric_mean():
    c = small()
    z = torch.tensor([[2.0, 3.0, 5.0]]).log().requires_grad_(True)
    mass, typed = c.scores(z)
    assert torch.allclose(mass.exp(), torch.full_like(mass, 0.5**0.5))
    assert torch.allclose(
        typed.exp(), mass.exp()[:, [0, 0, 1]] * torch.tensor([0.4, 0.6, 1.0])
    )
    mass.sum().backward()
    assert torch.isfinite(z.grad).all()
    net = Edges(4, c).eval()
    args = (torch.ones(1, 4), torch.tensor([[2, 2, 1, 0]]), torch.tensor([[1, -1]]))
    assert net.loss(*args, False) > net.loss(*args, True)
    net.loss(*args, True).backward()
    assert all(torch.isfinite(p.grad).all() for p in net.parameters())
