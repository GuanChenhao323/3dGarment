from signed_options import classify, decision


def test_pure_vs_mixed():
    assert classify([]) == [True] * 3
    a = {"ease", "gather"}
    assert classify([a, a]) == [False, False, True]
    assert not any(classify([a, {"seam_equal", "ease"}]))


def test_thresholds_prioritize_support_then_amount():
    z = {
        "bundle_kind": 10,
        "bundle_three": 4,
        "equal_ease": 9,
        "equal_gather": 3,
        "ease_gather": 9,
    }
    assert decision(z)["next"] == "support"
    z["bundle_kind"] = 11
    assert decision(z)["next"] == "joint"
    z["bundle_three"] = 5
    assert decision(z)["next"] == "equal_ease"
