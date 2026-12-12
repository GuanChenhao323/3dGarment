import pytest
from audit_program_use import compare


def test_operational_use():
    a, b, c, d = [["p", i] for i in range(4)]
    ops = [["ease", a, b, 0.05], ["gather", c, d, 1.2]]
    truth = [["ease", b, a, 0.05], ["gather", c, d, 1.4]]
    raw = {"valid": 1, "stable_cut": 0, "directed": 0}
    after = {"valid": 1, "stable_cut": 1, "directed": 1}
    t = {
        "equal": {"vertices": {}, "bad": [1]},
        "visual_program": {"vertices": {"p": [[0, 1]]}, "bad": []},
    }
    r = compare(ops, truth, raw, after, t)
    assert r["uses_non_equal"] == r["wrong_side"] == r["correct_non_equal"] == 1
    assert r["fixed_vs_equal"] == r["stable_added"] == r["different_vertices"] == 1
    with pytest.raises(ValueError):
        compare([["seam_equal", a, b], ["seam_equal", c, d]], truth, raw, after, t)


def test_missing_and_unmatched():
    x = {"valid": 0, "stable_cut": 0, "directed": 0}
    assert compare(None, [], x, x, {})["failed"]
    r = compare([["gather", ["p", 1], ["p", 2], 1.3]], [], x, x, {})
    assert r["unmatched_non_equal"] == 1 and not r["comparable"]


def test_counts_and_scores_are_separate():
    from audit_conditioned_use import merge_outcomes

    r = merge_outcomes({"equal": 17}, {"equal": {"t2": 1}, "visual_program": {"t2": 0}})
    assert r["equal"] == 17
    assert r["scores"]["equal"]["t2"] == 1
    assert r["scores"]["visual_program"]["t2"] == 0
