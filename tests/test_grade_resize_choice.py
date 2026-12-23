import pytest

from experiments.structure import grade_resize_choice as g


def test_false_certificate_stops():
    score = {
        "cert": 1,
        "risk": 0,
        "motion": 0,
        "cut": 0,
        "bad": 0,
        "emitted": 0.0,
        "lookup": 0.0,
    }
    s = {k: score for k in g.src.OPTIONS}
    old = {k: {"motion": 0, "ok": 1, "cut": 0, "own_fail": 0, "zero": 0} for k in s}
    row = {"scores": s, "choices": g.src.decision(s), "zero": 0}
    assert g.check_edit(row, old)["solutions"]["equal"]["ok"] == 1
    old["equal"]["ok"] = 0
    with pytest.raises(ValueError, match="False certificate"):
        g.check_edit(row, old)
