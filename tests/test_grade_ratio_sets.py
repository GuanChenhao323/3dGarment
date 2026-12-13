import pytest
from grade_ratio_sets import coverage, report


def design():
    def value(blocked, yes):
        return {
            "blocked": blocked,
            "joint_possible": yes,
            "verified": yes,
            "both_pass": yes,
            "hits": 2 - len(blocked),
            "both": yes,
            "over": 1 - yes,
            "own_bad": 0,
        }

    return {
        "eligible": 1,
        "merged": 1,
        "conflict": 1,
        "amount_only": 1,
        "plans": {"independent": ["0", "1"], "linked": ["0", "2", "1"]},
        "scores": {"0": value([0], 0), "1": value([1], 0), "2": value([], 1)},
    }


def test_distinct_witnesses_are_not_a_single_program():
    r = design()
    z = coverage(r, "independent", 5)
    assert z["recombine_bound"] == 1
    assert z["uncovered"] == 0 and z["min_local"] == 1
    assert z["compatible"] == z["resolved"] == z["verified"] == 0
    assert coverage(r, "linked", 1)["verified"] == 0
    assert coverage(r, "linked", 2)["slot_verified"] == 1
    assert coverage(r, "linked", 5)["slot_verified"] == 0
    assert coverage(r, "linked", 5)["verified"] == 1
    table = report([r], True)["sets.csv"]
    assert table[-1]["verified_wins"] == 1 and table[-2]["verified_wins"] == 0


def test_require_fixed_first_choice():
    r = design()
    r["plans"]["linked"].reverse()
    with pytest.raises(ValueError, match="Bad candidate"):
        coverage(r, "linked", 2)
