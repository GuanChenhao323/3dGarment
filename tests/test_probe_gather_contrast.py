import numpy as np
import pytest
from probe_gather_contrast import counts, pair_stats, paired_counts


def row(u, p):
    return {"d": 120, "u": u, "pred": p, "slot": 0, "correct": False}


def test_coincident_intervals_and_ties():
    a = row(0.5, [0.4, 0.6, 0.5, 0.5])
    b = row(0.8, [0.4, 0.4, 0.8, 0.8])
    n, ok, *_ = pair_stats([[a], [b]])
    assert n == 1 and ok.tolist() == [0, 0, 1, 1]
    assert pair_stats([[a], [row(0.51, [0.51] * 4)]])[0] == 0
    assert counts([a, b])[3].tolist() == [2.0, 2.0, 0.0, 0.0]


def test_ratio_of_cluster_totals():
    hit = counts([row(0.5, [0.5] * 4)])
    miss = counts([row(0.8, [0.4] * 4)] * 3)
    total, results = paired_counts([hit, miss])
    assert total[0, 1] / total[0, 0] == 0.25
    assert all(v["delta"] == 0 for v in results)
    with pytest.raises(ValueError):
        paired_counts([np.zeros((4, 4))])
