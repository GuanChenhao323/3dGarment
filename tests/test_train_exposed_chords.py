import pytest
import torch

from experiments.structure import train_exposed_chords as t


def test_orientation():
    labels = torch.tensor([[1.0, 0.1], [4.0, 0.3], [0.0, 0.0]])
    a, b = range(6), range(6)
    result, order = t.transport(a, b, dict(enumerate([3, 2, 0, 1, 5, 4])), labels)
    assert torch.equal(result, torch.tensor([[3.0, 0.3], [1.0, 0.1], [0.0, 0.0]]))
    assert order.tolist() == [2, 3, 1, 0, 5, 4]
    with pytest.raises(ValueError):
        t.transport(a, b, dict(enumerate([0, 2, 1, 3, 4, 5])), labels)


def test_squared_penalty_and_norm():
    z = torch.eye(2, dtype=torch.double)
    y = torch.tensor([[33.0, 44.0], [0.0, 220.0]], dtype=z.dtype)
    w = t.solve(z, y)
    assert torch.allclose(w, y / 11)
    assert torch.allclose(
        t.correction(z, w), torch.tensor([[3.0, 4.0], [0.0, 10.0]], dtype=z.dtype)
    )
