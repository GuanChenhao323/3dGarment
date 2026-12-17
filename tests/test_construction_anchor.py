import pytest
from audit_construction_anchor import classify, decision, outcome, reason


def test_threshold_requires_strict_majority():
    assert decision(4, 0, 4) == "insufficient"
    assert decision(3, 3, 6) == "mixed"
    assert decision(3, 2, 5) == "direct"
    assert decision(1, 4, 7) == "propagated"
    with pytest.raises(ValueError):
        decision(3, 3, 5)


def test_direction_and_amount_do_not_depend_on_predicted_geometry():
    a, b = ("p", 0), ("q", 0)
    z = ["ease", a, b, 0.1]
    truth = ("ease", a, 0.12, 112.0)
    assert reason(z, truth, b) == "opposite"
    assert reason(z, truth, a) == "correct"
    assert reason(z, ("ease", a, 0.12, 224.0), a) == "amount"
    assert reason(z, ("seam_equal", a, None, 30), a) == "equal"


def test_touched_by_unmatched_ease_counts_as_shared():
    a, b, c = ("p", 0), ("q", 0), ("p", 1)
    r = ("r", 0)
    v, w = ("x", 2), ("y", 1)
    links = [{"source": "unmatched"}, {"source": "gt_match", "gt": [v, w]}]
    labels, missing = classify(
        [(a, b, 0), (c, r, 0)],
        links,
        {(v, w): ("seam_equal", v, None, 60)},
        [["ease", a, b, 0.1], ["seam_equal", c, r]],
        [["seam_equal", c, r]],
        [[2, 2], [1, 1]],
        [[3, 2], [1, 1]],
    )
    assert labels == ["shared"] and missing == {"direct": 1}
    assert not outcome(set(), set(), 1, False)["final_pass"]
