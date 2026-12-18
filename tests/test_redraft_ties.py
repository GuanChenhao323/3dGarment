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
