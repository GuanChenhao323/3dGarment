from itertools import product

from break_redraft_ties import decide


def test_only_break_double_acceptance():
    for a, b, c in product(range(3), repeat=3):
        states = {
            k: {"accepted": v == 2, "usable": v > 0, "motion": m}
            for k, v, m in zip("GPE", (a, b, c), (200, 100, 300), strict=True)
        }
        r = decide(states)["choices"]
        assert r["lookup_min"] == ("P" if a == b == 2 else r["lookup"])
        assert r["native_min"] == r["native"]
        assert r["native_max"] == ("E" if a == c == 2 else r["native"])
        assert r["lookup_max"] == r["lookup"]


def test_equal_motion_retains_geometry():
    states = {k: {"accepted": True, "usable": True, "motion": 10000} for k in "GPE"}
    z = decide(states)
    for k in ("lookup", "native"):
        assert z["flags"][k] == [2, 2, "tie"]
        assert z["choices"][k + "_min"] == z["choices"][k + "_max"] == "G"


def test_bound_separates_opposite_conflicts_and_keeps_ties():
    from grade_redraft_ties import bounds

    rows = []
    for order, g in [("less", 0), ("more", 1), ("tie", 0), ("tie", 1)]:
        rows.append(
            {
                "flags": {"native": [2, 2, order]},
                "choices": {"G": "G", "E": "E"},
                "scores": {"G": {"verified": g}, "E": {"verified": 1 - g}},
            }
        )
    z = bounds(rows, "native", "verified")
    assert (z["flags"], z["motion"], z["union"]) == (2, 3, 4)
    assert z["less_than_half"] == 0
