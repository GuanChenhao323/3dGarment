import numpy as np
import pytest
from fit_edge_budgets import estimate, ridge


@pytest.mark.parametrize("n,p", [(2, 5), (6, 3), (4, 4)])
def test_ridge_primal_and_dual_match_direct_system(n, p):
    rng = np.random.default_rng(1212)
    x = rng.normal(size=(n, p))
    y = rng.normal(size=(n, 2))
    m = ridge(x, y, 4)
    u = x - x.mean(0)
    assert np.allclose(
        m[:-4], np.linalg.solve(u.T @ u + 4 * np.eye(p), u.T @ (y - y.mean(0)))
    )
    z, b = estimate(m, x.mean(0))
    assert np.allclose(z, b) and np.allclose(b, np.exp(y.mean(0)))


def test_singleton_and_extreme_inputs():
    m = ridge(np.array([[1.0]]), np.log([[10.0]]))
    assert np.isclose(estimate(m, np.array([-200.0]))[0][0], 10)
    m = ridge(np.array([[1.0], [2.0]]), np.log([[10.0], [25.0]]))
    assert np.isclose(estimate(m, np.array([1e10]))[0][0], 25)
    with pytest.raises(ValueError):
        estimate(m, np.array([1.0, 1.0]))


def test_directed_residual_and_limit():
    from rank_edge_budgets import penalty

    assert penalty(200, 100, ["gather", 0, 2]) == 0
    assert penalty(200, 100, ["gather", 1, 2]) == 1
    assert penalty(110, 100, ["ease", 0, 0.12]) == 0
    assert penalty(100, 110, ["ease", 0, 0.12]) == pytest.approx(0.7)
    assert penalty(10, 13, 0) == 0
    assert penalty(10, 23, 0) == 1
    with pytest.raises(ValueError):
        penalty(0, 10, 0)


def test_centered_score_cancels_mask_mean_and_detects_shift():
    from rank_edge_budgets import score

    codes = {"procedure": [["gather", 0, 2]], "length": [0]}
    r = score([("a", "b", 0)], {"a": [100, 100, 200], "b": [100, 100, 100]}, codes, 3)
    assert r["equal"] == r["measured"] == r["declared"] == 3
    assert r["shift"] == 2 and r["uncentered"] == 4 and r["length_only"] == 1


def test_screen_requires_matched_controls_and_preserved_coverage():
    from grade_edge_budgets import decision

    stats = {
        (s, m): {"incidence": 50, "exact": 20}
        for s in ("all", "novel")
        for m in ("declared", "measured", "joint")
    }
    stats["all", "declared"]["incidence"] += 5
    assert decision(stats)["overall"] == 1
    stats["all", "measured"]["incidence"] += 3
    assert not decision(stats)["draw"]
    stats["novel", "declared"]["incidence"] += 3
    stats["all", "declared"]["exact"] -= 2
    assert decision(stats)["novel"] == 1
    stats["all", "declared"]["exact"] -= 1
    assert not decision(stats)["draw"]
