import pytest
import torch
from train_scaled_worst import loss


def row(span):
    xy = torch.tensor([[0.0, 0.0], [1.0, 0.0], [span, 0.0]])
    return (
        xy,
        xy,
        torch.tensor([[0, 1], [1, 2]]),
        torch.zeros(2, dtype=torch.long),
        torch.zeros(2, 4),
        torch.zeros(1, 2, 2),
    )


def test_separate_designs_keep_local_indices():
    a, b = row(2.0), row(4.0)
    layer = torch.nn.Identity()
    u, v = loss(layer, [a, b])
    assert u == 0 and v > 0
    torch.testing.assert_close(v, (loss(layer, [a])[1] + loss(layer, [b])[1]) / 2)
    with pytest.raises(ValueError):
        loss(layer, [(*a[:-1], torch.zeros(2, 2, 2))])
