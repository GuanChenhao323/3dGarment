import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from experiments.structure import panel_feedback as feedback


def test_exchange():
    idx = torch.tensor([[0, 1], [4, 5], [2, 0], [7, 8]])
    top = feedback.base.topology([3, 3, 3, 3], idx, 12)
    v = torch.tensor([[1.0], [2.0], [4.0], [8.0]])
    expected = torch.tensor([[3.0], [1.0], [1.0], [0.0]])
    assert torch.equal(feedback.exchange(v, idx, top, "neighbor"), expected)
    assert torch.equal(feedback.exchange(v, idx.flip(0), top, "neighbor"), expected)
    assert torch.equal(feedback.exchange(v, idx, top, "local")[-1], torch.zeros(1))
    y = torch.arange(24.0).reshape(-1, 2)
    assert torch.equal(feedback.extent(y, top), torch.full((4, 2), 4.0))
    delta = torch.tensor([[2.0, -5.0], [-1.0, 4.0], [0.0, 3.0], [11.0, 13.0]])
    assert torch.equal(feedback.extent(y + delta[top[0]], top), feedback.extent(y, top))


def test_normalized_feedback():
    idx = torch.tensor([[0, 1], [4, 5]])
    top = feedback.base.topology([3, 3], idx, 6)
    y = torch.tensor(
        [[0.0, 0.0], [10.0, 0.0], [0.0, 20.0], [10.0, 10.0], [0.0, 10.0], [10.0, 0.0]]
    )
    z = feedback.normalize(y, top)
    torch.testing.assert_close(
        z, feedback.normalize(y * torch.tensor([2.0, 4.0]) + 6, top)
    )
    layer = feedback.Feedback()
    x = torch.zeros(6, 156)
    x[:, 96:98] = (y / 120).asinh()
    k = torch.zeros(2, dtype=torch.long)
    c = torch.zeros(2, 4)
    r = feedback.corner.labels([0])
    cached = feedback.frozen(feedback.base.Vectors(), x, idx, k, c, r, top)
    for mode in feedback.MODES:
        out = layer(cached, idx, k, c, r, top, mode)
        assert all(torch.equal(v, w) for v, w in zip(out, cached[1], strict=True))
        out[0][0].sum().backward()
        assert layer.correct[-1].weight.grad.abs().sum() > 0
