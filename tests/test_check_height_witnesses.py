import pytest

from experiments.structure.check_height_witnesses import reconcile, stage


def result():
    return {
        "valid": 1,
        "complete": 1,
        "full_rule": 1,
        "directed": 1,
        "self_pass": 1,
        "t1_fail": 0,
        "t2": 1,
        "stable_cut": 1,
        "joint": 1,
        "verified": 1,
    }


def test_independent_rechecks_can_remove_a_common_win():
    h = result()
    m = {**h, "stable_cut": 0, "joint": 0, "verified": 0}
    bounds = {
        k: 1
        for k in (
            "height",
            "mode",
            "both",
            "height_length",
            "mode_length",
            "both_length",
            "height_self",
            "mode_self",
        )
    }
    bounds.update(
        dict.fromkeys(
            (
                "height_only",
                "mode_only",
                "height_length_only",
                "mode_length_only",
                "length_and_advantage",
            ),
            0,
        )
    )
    scores = {"raw": h, "predicted": h, "mode": m}
    v = reconcile(bounds, scores)
    assert v["joint_gain"] == v["m_rematch"] == 1
    assert v["height_length_only"] == 0
    bounds["both_length"] = 0
    with pytest.raises(ValueError, match="outside search"):
        reconcile(bounds, scores)


def test_official_assignment_may_miss_a_witness():
    r = result()
    assert stage({**r, "complete": 0}, r) == "assignment"
    assert stage(r, {**r, "full_rule": 0}) == "instruction"
    assert stage(r, {**r, "directed": 0}) == "reference"
    assert stage(r, {**r, "t1_fail": 1}) == "cut"
    assert stage(r, {**r, "t2": 0}) == "t2"
