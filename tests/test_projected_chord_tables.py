import pytest
from trace_projected_chords import stage


def test_verification_failure_order():
    before = [{"stitch": 0, "gt": 1}]
    after = [{"stitch": 0, "gt": 1}]
    tr = {
        "initial": {"correspondence": before, "bad": [0]},
        "final": {"rematch": {"correspondence": after, "bad": []}, "over": []},
    }
    score = {
        "valid": 1,
        "verified": 1,
        "matched": 1,
        "fixed": 1,
        "harmed": 0,
        "over": 0,
        "complete": 1,
        "t2": 1,
        "t1_fail": 0,
    }
    assert stage(score, tr) == "verified"
    after[0]["gt"] = 0
    with pytest.raises(ValueError):
        stage(score, tr)
    score["verified"] = 0
    assert stage(score, tr) == "rematch"
    score["t2"] = 0
    assert stage(score, tr) == "t2"
    score["t1_fail"] = 1
    assert stage(score, tr) == "cut"
    score.update(fixed=0, over=1)
    tr["final"]["over"] = [0]
    assert stage(score, tr) == "residual"
    score["complete"] = 0
    assert stage(score, tr) == "incomplete"
    assert stage({"valid": 0}, None) == "invalid"
