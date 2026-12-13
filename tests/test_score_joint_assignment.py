import pytest
from anonymous_pattern import CLOSE, END, FREE, OPEN
from score_anonymous_beam import shape
from score_joint_assignment import ARMS, compare, positional


def test_separate_flip_from_pointer():
    t = [OPEN, OPEN, CLOSE, CLOSE, END]
    a = [OPEN + 1, OPEN + 2, CLOSE, CLOSE, END]
    b = [OPEN, OPEN, CLOSE + 1, CLOSE, END]
    assert positional(t, a) == {
        "seams": 2,
        "partner": 2,
        "flip": 1,
        "partner_flip": 1,
        "full": 0,
    }
    assert positional(t, b)["partner_flip"] == 0
    with pytest.raises(ValueError):
        positional(t, [FREE, *b])
    rejected = compare(t, shape(t), dict.fromkeys(ARMS))
    assert not any(v["valid"] for v in rejected.values())
    with pytest.raises(ValueError):
        compare(t, shape(t), {"original": t, "separate": b, "joint": None})
