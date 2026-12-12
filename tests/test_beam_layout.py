import pytest

torch = pytest.importorskip("torch")
from beam_layout import beam, measure, pools
from train_layout import Planner


@torch.no_grad()
def test_scores_and_lengths():
    torch.manual_seed(9)
    m = Planner(5).eval()
    m.count.bias[:8] += 9
    x = torch.randn(2, 5)
    for xi, roll, rows in zip(x, m.greedy(x), beam(m, x), strict=True):
        v = pools(roll, rows)
        assert len(v["multi_count"]) == 64 and len(v["top_count"]) == 8
        z = m.encoder(xi[None])
        for plan, score in rows:
            n = len(plan)
            out, _ = m.step(z, torch.tensor([n]), torch.tensor([[0] + plan[:-1]]))
            expected = (
                m.count(z).log_softmax(1)[0, n - 1]
                + out.log_softmax(-1)[0, torch.arange(n), torch.tensor(plan) - 3].sum()
            )
            assert score == pytest.approx(float(expected), abs=1e-5)


def test_count_hit_without_coverage():
    r = measure([[5, 3], [40] * 40], [3, 5], True, True)
    assert r["within_limit"] == r["count"] == r["unordered"] == 1
    assert r["ordered"] == r["covered_recoverable"] == r["ordered_novel"] == 0
