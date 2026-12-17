import pytest
from design_edit import outcome, sign


def test_unavailable_is_not_a_pass():
    assert not outcome(0, 0, [], [])["behavior"]
    with pytest.raises(ValueError):
        outcome(1, 1, [], [])


def test_joint_and_behavior_differ():
    assert outcome(1, 0, [0, 1], [0, 1])["behavior"]
    z = outcome(1, 1, [1, 0], [0, 1])
    assert z["false"] and z["miss"] and not z["intersection"]
    assert not outcome(1, 1, [0], [0])["active_pass"]


def test_sign_with_ties_removed():
    assert sign(0, 0) == 1
    assert sign(4, 0) == 0.125
    assert sign(0, 6) == 0.03125
