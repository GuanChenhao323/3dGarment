import numpy as np

from scripts.select_gather_measurement import conditioned_shift, edge_scores


def test_shape_update_translates_neither_panel_nor_null_request():
    xy = np.array([[0.0, 0], [4.0, 0], [4.0, 3]])
    ends = [(0, 1), (1, 2)]
    p = np.eye(6)
    shift = conditioned_shift(xy, ends, p, {0: 2}, [1.0])
    np.testing.assert_allclose(shift.mean(axis=0), [0, 0], atol=1e-12)
    np.testing.assert_allclose(shift[:, 0], [-0.96, 0.96, 0])
    np.testing.assert_allclose(
        conditioned_shift(xy, ends, p, {0: 0, 1: 0}, [1.0, 1.0]), 0
    )


def test_measurement_utility_matches_direct_posterior_trace_reduction():
    xy = np.array([[1, 2], [4, 2], [4, 6]], dtype=float)
    ends = [(0, 1), (1, 2)]
    cov = np.diag([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    g = [np.array([-1.0, 0, 1, 0, 0, 0]), np.array([0.0, 0, 0, -1.0, 0, 1.0])]
    center = np.kron(np.eye(3) - np.ones((3, 3)) / 3, np.eye(2))
    precision = np.linalg.inv(cov)
    known = precision + 12 * np.outer(g[0], g[0])
    expected = [
        np.trace(
            center
            @ (np.linalg.inv(known) - np.linalg.inv(known + 12 * np.outer(v, v)))
            @ center.T
        )
        for v in g
    ]
    np.testing.assert_allclose(edge_scores(xy, ends, precision, known=(0,)), expected)
    np.testing.assert_allclose(
        edge_scores(xy + 70, ends, precision, known=(0,)), expected
    )
