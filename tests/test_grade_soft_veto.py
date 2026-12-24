from experiments.structure.draw_soft_veto import NAMES
from experiments.structure.grade_soft_veto import REV, failure, translate


def test_soft_labels():
    scores = {"keep": 1, "soft": 2, "weak": 3, "within": 4}
    assert translate(translate(scores, REV), NAMES) == scores
    assert REV["within"] == "random"


def test_joint_transition_priority():
    z = dict.fromkeys(
        (
            "valid",
            "complete",
            "signed_verified",
            "full_rule",
            "self_pass",
            "signed_joint",
        ),
        1,
    )
    assert failure(z) == "pass"
    assert failure({**z, "full_rule": 0, "self_pass": 0, "signed_joint": 0}) == "rule"
    assert (
        failure({**z, "complete": 0, "signed_verified": 0, "signed_joint": 0})
        == "incomplete"
    )
