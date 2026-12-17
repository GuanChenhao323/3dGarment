import pytest
from summarize_supported import ARMS, gates, reason


def test_diagnose_same_assignment_and_cut():
    z = {
        "valid": 1,
        "complete": 1,
        "directed": 1,
        "verified": 0,
        "stable_cut": 0,
        "cut_directed": 0,
    }
    assert reason(z) == "cut"
    z["cut_directed"] = 1
    assert reason(z) == "rematch"
    z["complete"] = 0
    assert reason(z) == "assignment"
    z["verified"] = 1
    with pytest.raises(ValueError):
        reason(z)


def test_verification_cannot_prove_joint():
    s = [
        {
            "support": "all",
            "method": k,
            "n": 500,
            "joint": 33,
            "t1_fail": 11,
            "iou_sum": 330000000,
            "f1_sum": 270000000,
        }
        for k in ARMS
    ]
    pairs = [
        {"control": k, "metric": m, "lo_ppm": 1, "graph_lo": int(m == "verified")}
        for k in ARMS[1:]
        for m in ("joint", "verified")
    ]
    gate = gates(s, pairs)
    assert all(a["pass_all"] and not a["joint_intervals"] for a in gate)
    s[1]["iou_sum"] += 1000001
    assert not gates(s, pairs)[0]["pass_all"]
    s[1]["iou_sum"] -= 1
    assert gates(s, pairs)[0]["pass_all"]
