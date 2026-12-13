import pytest
from audit_role_amount import prediction


def test_compare_declared_ratios_only_after_role_agrees():
    rule = ["gather", 1, 2.0]
    op = ["gather", ["a", 0], ["b", 0], 1.5]
    assert prediction(rule, 1, op, 180)["mm"] == pytest.approx(30)
    assert prediction(rule, 0, op, 180) == {"role": "wrong_side"}
    assert prediction(rule, None, op, None) == {"role": "false_gather"}
    assert prediction(0, 1, op, 180) == {"role": "none"}
