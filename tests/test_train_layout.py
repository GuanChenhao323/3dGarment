import numpy as np
import pytest

torch = pytest.importorskip("torch")
from train_layout import END, NEXT, Planner, boundaries


def test_delimiters():
    a = np.zeros((13, 4), dtype=np.int16)
    a[[3, 8, 12], :3] = [[NEXT, 0, 3], [END, 1, 4], [END, 0, 3]]
    offsets = np.array([0, 9, 13])
    assert boundaries(a, offsets)[:, :3].tolist() == [[3, 4, 0], [3, 0, 0]]
    a[8, 2] = 3
    with pytest.raises(ValueError):
        boundaries(a, offsets)


def test_causal_rollout():
    torch.manual_seed(2)
    m = Planner(10).eval()
    x = torch.randn(2, 10)
    z = m.encoder(x)
    n = torch.tensor([3, 2])
    prev = torch.tensor([[0, 8, 4], [0, 5, 7]])
    a, _ = m.step(z, n, prev)
    h = None
    for i in range(3):
        b, h = m.step(z, n, prev[:, i : i + 1], i, h)
        torch.testing.assert_close(a[:, i : i + 1], b)
    y = torch.tensor([[8, 4, 4], [5, 7, 0]])
    m.loss(x, y).backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()
    )
    for r, k in zip(m.greedy(x), m.count(z).argmax(1) + 1, strict=True):
        assert len(r) == k and min(r) >= 3 and max(r) <= 40
