import math

from anonymous_pattern import CLOSE, END, FREE, OPEN
from audit_assignment_intent import grade, normalized, summarize_bucket
from score_anonymous_beam import shape


def test_side_and_amount_are_distinct():
    assert normalized(OPEN + 2, 4) == 3 and normalized(OPEN, 4) == 4
    assert normalized(OPEN + 3, 0) == 0 and normalized(OPEN + 2, 1) == 2
    a = bytes([OPEN, FREE, CLOSE, END])
    b = bytes([OPEN + 2, FREE, CLOSE, END])
    p, slots, diff = summarize_bucket(
        [(a, [(3, math.log(2))]), (b, [(3, math.log(1.1))])]
    )
    assert not diff and p == a and slots[0][3] and not slots[0][2]


def test_missing_and_wrong_amount():
    t = [OPEN, FREE, CLOSE, END]
    truth = [(3, math.log(1.5), 120)]
    a = grade(t, shape(t), truth, None)
    assert a["other"] == 1 and not a["other_support"]
    b = grade(t, shape(t), truth, (t, [(3, math.log(1.1), False, False)], False))
    assert b["other_role"] and b["pair_flip"] and not b["other_hit"]
