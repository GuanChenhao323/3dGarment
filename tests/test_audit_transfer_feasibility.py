import pytest
from audit_transfer_feasibility import case


def test_invalid_remains_distinct_from_no_matched_gather():
    stats = {"raw": {"valid": 0}, "program": {"verified": 0}}
    src = {"direct": {"drawing": {"status": "limit"}}}
    grade = {"checks": {"direct": stats}}
    assert case(src, grade, "direct")["family"] == "rejected"
    stats["program"]["verified"] = 1
    with pytest.raises(ValueError):
        case(src, grade, "direct")


def test_select_correct_drawing_trace():
    src = {"paired": {"drawing": {"status": "ok"}}, "rules": {}}
    grade = {
        "checks": {
            "paired": {"raw": {"valid": 1, "complete": 0}, "program": {"verified": 0}}
        },
        "proof": {"paired": {"initial": {"ops": [["gather", None, None, 1.3]]}}},
    }
    assert case(src, grade, "paired")["family"] == "other"
