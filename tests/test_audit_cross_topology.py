import pytest
from audit_cross_topology import sensitivity, summarize


def test_exact_randomization():
    assert sensitivity([1, 1, 1, 0])["p_ppm"] == 250000
    assert sensitivity([1, -2, 1])["p_ppm"] == 1000000
    assert sensitivity([0])["share_ppm"] == 0
    with pytest.raises(ValueError):
        sensitivity([])


def test_cluster_before_sign_and_preserve_zeros():
    bad = {
        "equal_count": [],
        "median_count": [],
        "measured": [0, 1],
        "program_measured": [0],
        "measured_program": [1],
    }
    r = {"bad": bad, "labels": ["ordinary", "other"], "cluster": "A"}
    e = {"bad": {key: [] for key in bad}, "labels": [], "cluster": "B"}
    t = summarize([r, r, e])[0]
    assert t["net"] == 2 and t["matched"] == 4 and t["drop_max_gain"] == 0
    assert t["positive"] == 1 and t["clusters"] == 2 and t["p_ppm"] == 1000000
