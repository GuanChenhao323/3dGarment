import pytest
from audit_plain_limits import diagnose, stage


def test_early_limits():
    row = {"raw": {"valid": 0, "complete": 0}}
    assert diagnose(row, None, None, None)["stage"] == "rejected"
    row["raw"]["valid"] = 1
    assert stage(row, [], []) == "unmatched"
    row["raw"]["complete"] = 1
    row["reference"] = 0
    assert stage(row, [1], [1, 3]) == "chord"
    assert stage(row, [], [3]) == "direction"
    assert stage(row, [], []) == "joint"
    with pytest.raises(ValueError):
        stage(row, [2], [1])


def test_actual_verification():
    v = dict.fromkeys(["directed", "cut_directed", "stable_cut", "verified"], 0)
    r = {"raw": {"valid": 1, "complete": 1}, "reference": 1, "scores": {"declared": v}}
    for k, s in zip(v, ["residual", "cut", "rematch", "t2_fail"], strict=True):
        assert stage(r, [], []) == s
        v[k] = 1
    assert stage(r, [], []) == "verified"
    with pytest.raises(ValueError):
        stage(r, [], [1])
