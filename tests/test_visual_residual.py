import numpy as np

from experiments.structure.visual_residual import diffscore, pairs, regression, whiten


def test_joint_budgets_and_collisions():
    a, b = pairs(
        [set(), {1}, {2}, {1, 2}],
        np.array([[9, 1], [11, 1], [7, 1], [8, 1]]),
        np.array([1, 1]),
        np.array([10, 3]),
    )
    assert list(zip(a, b, strict=True)) == [(0, 0), (0, 2), (0, 3), (1, 2)]
    a, b = pairs([set()], np.array([[3, 1]]), [1, 1], [7, 2])
    assert a.tolist() == b.tolist() == [0]


def test_complete_quadratic_with_interaction():
    d = np.array([[0.0, 0.0], [2.0, 3.0], [-1.0, 2.0]])
    r = np.array([3.0, -1.0])
    a = np.array([0, 0, 0, 1])
    b = np.array([0, 1, 2, 2])
    full = 0.5 * (((r - d[a] - d[b]) ** 2).sum(1) - r @ r)
    s = diffscore(d, r, a, b)
    assert np.allclose(s, full) and not np.isclose(s[-1], s[1] + s[2])


def test_intercept_and_covariance():
    ids = np.array([[0, 2], [1, 2], [0, 3], [1, 3]])
    x = np.array([[4.0, 0.0], [2.0, 1.0], [5.0, 0.0], [1.0, 3.0]])
    w, b, L = regression(ids, x, 4)
    e = x - b - w[ids].sum(1)
    assert np.allclose(e.mean(0), 0)
    c = e.T @ e / 4
    C = 0.9 * c + 0.05 * np.eye(2) * np.trace(c)
    z = whiten(e, L)
    assert np.allclose(z @ z.T, e @ np.linalg.solve(C, e.T))
