import pytest
import torch

from experiments.structure import fit_contact_counts as m


def test_parallel_and_self_stitches():
    t = [
        (("x", 0), ("y", 1), True),
        (("y", 0), ("x", 1), False),
        (("x", 3), ("x", 4), True),
    ]
    assert m.amounts(t) == (3, 2, 1)
    with pytest.raises(ValueError):
        m.amounts([])


def test_training_signal():
    y = torch.tensor([[1, 1, 0], [3, 2, 1]])
    for mode in m.ARMS:
        z = torch.zeros(2, 3, m.K, requires_grad=True)
        loss, parts = m.objective(z, y, mode)
        assert torch.allclose(parts, torch.tensor(float(m.K)).log().expand(3))
        loss.backward()
        assert torch.all(z.grad[:, 0].abs().sum(1) > 0)
        assert bool(z.grad[:, 1:].abs().sum() > 0) == (mode == "joint")


def test_head_shape():
    assert m.network()(torch.zeros(4, 1440)).shape == (4, 3, 161)
