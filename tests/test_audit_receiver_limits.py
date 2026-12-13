import pytest
from audit_receiver_limits import stage


def test_limits_have_priority_over_rule_replacement():
    v = {"verified": 0, "directed": 0, "cut_directed": 0, "stable_cut": 0}
    r = {
        "raw": {"valid": 1, "complete": 0},
        "scores": {"declared": v, "independent": {"verified": 0}},
        "reference": 0,
    }
    assert stage("exact", r) == "unmatched"
    assert stage("missing_wiring", r) == "missing"
    r["raw"]["complete"] = 1
    assert stage("free", r) == "blocked"
    r["reference"] = 1
    assert stage("exact", r) == "residual"
    v["directed"] = 1
    assert stage("exact", r) == "cut"
    v["cut_directed"] = 1
    assert stage("multi", r) == "rematch"
    v["verified"] = 1
    assert stage("exact", r) == "rule"
    with pytest.raises(ValueError):
        stage("incompatible", r)
