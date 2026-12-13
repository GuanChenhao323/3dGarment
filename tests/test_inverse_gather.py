import numpy as np
import pytest
import torch
from train_inverse_gather import GRID, choose, directions, model, objective, targets


def test_window_matches_exhaustive_atom_search():
    rng = np.random.default_rng(32)
    for d in [0.0, 5.1, 20.0, 80.0, 179.0, 510.0, 1400.0, 3000.0]:
        p = rng.dirichlet(np.ones(len(GRID)))
        r = choose(p, d)
        covered = p[np.abs(GRID - 1 / r["window"]) * d <= 3].sum()
        expected = max(p[(GRID >= u) & ((GRID - u) * d <= 6)].sum() for u in GRID)
        assert covered == pytest.approx(expected)
        assert r["median"] == pytest.approx(1 / GRID[np.searchsorted(p.cumsum(), 0.5)])


def test_law_can_disagree_without_changing_input():
    p = np.zeros_like(GRID)
    p[[2, 128, 250]] = [0.44, 0.2, 0.36]
    v = choose(p, 220)
    assert v["window"] == pytest.approx(1 / GRID[2])
    assert v["median"] == pytest.approx(1 / GRID[128])
    assert choose(p, 1.0)["window"] == v["median"]
    for bad, d in [(p, -0.1), (p, np.nan), (p * 0, 30), (p[:12], 30)]:
        with pytest.raises(ValueError):
            choose(bad, d)


def test_inverse_targets_preserve_mean_and_boundaries():
    r = torch.tensor([1.1, 1.58, 3.0])
    t = targets(r.log())
    assert torch.allclose(t.sum(1), torch.ones(len(r)))
    assert torch.allclose(t @ torch.tensor(GRID, dtype=t.dtype), 1 / r)
    with pytest.raises(ValueError):
        targets(torch.tensor([0.0]))
    loss = objective(model()(torch.randn(3, 392)), t)
    assert torch.isfinite(loss)
    loss.backward()


def test_side_swap_exchanges_order():
    x = torch.randn(4, 156)
    ij = torch.tensor([[0, 1], [2, 3]])
    assert torch.equal(directions(x, ij).flip(1), directions(x, ij.flip(0)))
