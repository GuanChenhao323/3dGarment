import numpy as np
import pytest
from contour_covariance import fit, prior, residual, solve, system


def test_modes_keep_translation_and_prior_correlations():
    y = np.array([[0, 0], [2, 0], [0, 2]], float)
    rng = np.random.default_rng(2)
    sample = np.stack([y * (1 + j) + rng.normal(size=2) for j in range(12)])
    m = fit(sample)
    for mode in ("full", "diagonal", "isotropic"):
        a, h, b = prior(y, m, mode)
        np.testing.assert_allclose(a.reshape(-1, 2).mean(0), y.mean(0))
        np.testing.assert_allclose(h @ np.tile(np.eye(2), (3, 1)), 0, atol=1e-10)
        np.testing.assert_allclose(h @ b @ h, h, atol=1e-9)
        assert np.linalg.eigvalsh(h).min() > -1e-8
        assert np.linalg.eigvalsh(b).min() > 0
        if mode == "isotropic":
            np.testing.assert_allclose(a, y.ravel(), atol=1e-12)
    np.testing.assert_allclose(fit(sample + 91)[0], m[0], atol=1e-10)
    assert not np.allclose(prior(y, m, "diagonal")[1], prior(y, m, "full")[1])


def example():
    y = np.array([[1, 1], [80, 9], [110, 109], [-5, 100]], float)
    p = {
        "name": "a",
        "verts": y.tolist(),
        "edges": [
            ["quad", [4, -8]],
            ["arc", 6],
            ["line"],
            ["cubic", [13, 22], [5, -20]],
        ],
    }
    obj = {
        "panels": [p],
        "stitches": [[["a", 0], ["a", 1], 1], [["a", 2], ["a", 3], 0]],
    }
    return y, system(obj, [["gather", 1, 1.65], ["ease", 0, 0.05]])


@pytest.mark.parametrize("equal", [False, True])
def test_curve_derivatives_accumulate_at_shared_vertices(equal):
    y, sys = example()
    x = y.ravel()
    r, j = residual(x, sys, equal, True)
    delta = 1e-4
    numeric = np.array(
        [
            (residual(x + dx, sys, equal) - residual(x - dx, sys, equal)) / (2 * delta)
            for dx in np.eye(len(x)) * delta
        ]
    )
    np.testing.assert_allclose(j, numeric.T, atol=1e-6)
    np.testing.assert_allclose(j @ np.tile([3, 7], 4), 0, atol=1e-10)
    assert sys[0].tolist() == [1, 0, 2, 3]
    assert r[0] > 10 if equal else r[0] < -10


def test_iterative_step_is_monotone():
    y, sys = example()
    a, h, b = prior(y, fit([y, 1.2 * y]), "full")
    z, history = solve(a, h, b, sys)
    assert 2 <= len(history) <= 5 and max(np.diff(history)) < 0
    np.testing.assert_allclose(z.reshape(-1, 2).mean(0), y.mean(0))
    assert np.linalg.norm(residual(z, sys)) < np.linalg.norm(residual(a, sys))
