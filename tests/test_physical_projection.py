import pytest

from experiments.structure.grade_physical_projection import decision
from experiments.structure.project_physical_ratios import METHODS, check_rules


def test_program_controls():
    r = {k: [0, ["ease", 0, 5], ["gather", 1, 1.2]] for k in METHODS}
    r["physical"][-1][-1] = 1.24
    check_rules(r, 3)
    for x in (
        0,
        ["ease", 1, 3],
        ["gather", 0, 1.24],
        ["gather", 1, float("nan")],
        ["gather", 1, 3.1],
    ):
        r["physical"][-1] = x
        with pytest.raises(ValueError):
            check_rules(r, 3)
    with pytest.raises(ValueError):
        check_rules(r, 4)


def test_only_advance_with_joint_and_guardrails():
    b = {
        "n": 500,
        "verified": 110,
        "t1_fail": 4,
        "iou_sum": 430000000,
        "f1_sum": 440000000,
    }
    a = {**b, "f1_sum": 439000000}
    assert decision(a, b, 1)["advance"]
    assert not decision(a, b, 0)["advance"]
    for k, v in (("t1_fail", 5), ("verified", 109), ("f1_sum", 438999999)):
        assert not decision({**a, k: v}, b, 1)["advance"]
