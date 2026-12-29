"""Tests of equal target weights and the dependence of repeated layouts."""

import numpy as np

from experiments.structure import exchange_stats as stats


def test_average_partners_before_targets():
    zero = dict.fromkeys(stats.METRICS, 0)
    one = {**zero, "joint": 1, "cd_um": 60}
    x = stats.means(
        {"peers": [1, 2, 3], "paths": [[one, zero, one, zero], [one, one, zero, zero]]}
    )
    assert x[:, 0].tolist() == [
        1000000,
        500000,
        500000,
        0,
        500000,
        500000,
        1000000,
        0,
        0,
        0,
    ]
    assert x[:4, -1].tolist() == [60, 30, 30, 0]


def test_cluster_bootstrap():
    x = np.array([0.0, 2.0, 3.0, 6.0, 9.0])[:, None, None]
    v = stats.resample(x, [7, 7, 8, 8, 8])
    assert np.array_equal(v[:, 0, 0], [1.0, 6.0])
    assert np.array_equal(stats.resample(x, [7] * 5)[:, 0, 0], [4.0, 4.0])
