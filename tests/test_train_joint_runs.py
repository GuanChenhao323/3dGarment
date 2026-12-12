import pytest

torch = pytest.importorskip("torch")
from train_joint_runs import MODES, CountModel


def test_matched_history_only():
    x = torch.randn(2, 5, 288)
    t = torch.tensor([[0, 1, 1, 1, 1], [0, 2, 2, 2, 2]])
    counts = []
    for mode in MODES:
        torch.manual_seed(1212)
        head = CountModel(mode)
        counts.append(sum(p.numel() for p in head.parameters()))
        a, _ = head(x, t)
        b, _ = head(x, t.flip(0))
        assert torch.equal(a[:, :1], b[:, :1])
        assert torch.equal(a, b) == (mode == "independent")
        h = None
        z = []
        for i in range(t.size(1)):
            v, h = head(x[:, i : i + 1], t[:, i : i + 1], h)
            z.append(v)
        assert torch.allclose(a, torch.cat(z, dim=1), atol=1e-6)
    assert len(set(counts)) == 1
