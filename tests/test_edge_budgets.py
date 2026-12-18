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
