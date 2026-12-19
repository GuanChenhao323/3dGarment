import pytest
from fixed_stitch_cross import contrast, cross_sets, tables


def test_effect_of_reassignment_only():
    z = cross_sets(3, 5, {0}, {0}, {1}, {1})
    assert z["geometry2"] == 0 and z["assignment2"] == 4
    assert z["interaction2"] == 0 and z["total2"] == 4


def test_both_paths_and_reversal():
    z = cross_sets(5, 4, {0, 1}, {0, 2}, {1, 2}, set())
    reverse = cross_sets(4, 5, set(), {1, 2}, {0, 2}, {0, 1})
    assert z["geometry2"] == 2 and z["assignment2"] == 0
    assert z["gain0"] == z["loss0"] == 1
    assert z["gain1"] == 2 and z["interaction2"] == 4
    for k in ("geometry2", "assignment2", "total2"):
        assert z[k] == -reverse[k]
    with pytest.raises(ValueError):
        cross_sets(1, 2, {1}, set(), set(), set())


def test_rejection_and_cut():
    a = {"complete": 0, "verified": 0, "joint": 0}
    b = dict.fromkeys(a, 1)
    miss = contrast(a, b, None, object())
    good = {
        **miss,
        **cross_sets(1, 1, {0}, set(), {0}, set()),
        "both": 1,
        "same": 1,
        "both_complete": 1,
        "new_cut": 0,
        "fixed_cut": 1,
    }

    def row(x):
        return {
            "results": dict.fromkeys(("graph_shape", "shape_free", "graph_free"), x)
        }

    t = tables("curve", [row(miss), row(good)])
    g = t["curvecross_changes.csv"][0]
    assert (
        g["n"],
        g["crossed"],
        g["verified"],
        g["uncrossed"],
        g["both_same"],
        g["cut_change"],
    ) == (2, 1, 2, 1, 1, 1)
    assert t["curvecross_intervals.csv"][0]["avg_ppm"] == 1000000
