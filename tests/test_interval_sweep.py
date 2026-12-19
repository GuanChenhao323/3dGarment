import numpy as np
from predict_interval_neighbors import sweep


def test_single_point_and_widest_segment():
    lo = np.array([1.0, 2.0, 4.0])
    hi = np.array([2.0, 3.0, 6.0])
    w = np.array([[1.0, 1.0, 1.0], [1.0, 1.0, 2.0], [2.0, 1.0, 4.0]])
    score, v = sweep(lo, hi, w, 1.5)
    np.testing.assert_array_equal(score, [2, 2, 4])
    np.testing.assert_array_equal(v, [2, 5, 5])
    assert sweep(lo, hi, w, 2.0)[1][1] == 2.0


def test_sweep_against_complete_endpoint_search():
    rng = np.random.default_rng(1212)
    for n in range(1, 32):
        lo, hi = np.sort(rng.integers(0, 16, (2, n)), axis=0)
        weights = rng.integers(1, 8, (12, n)).astype(float)
        score, v = sweep(lo, hi, weights, 7.0)

        def at(t, weights=weights, lo=lo, hi=hi):
            return weights[:, (lo <= t) & (t <= hi)].sum(1)

        best = np.max([at(t) for t in range(16)], 0)
        np.testing.assert_array_equal(best, score)
        np.testing.assert_array_equal(best, [at(x)[i] for i, x in enumerate(v)])
        assert np.all(v[best == at(7.0)] == 7.0)
