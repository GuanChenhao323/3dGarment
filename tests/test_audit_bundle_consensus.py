import pytest
from audit_bundle_consensus import label, recover


def test_independent_receiver_and_amount():
    a, b = ("a", 0), ("b", 1)
    truth = {(a, b): ("gather", b, 1.2, 120)}
    t = {"gt": [a, b]}
    assert recover(t, truth, ["gather", 1, 1.21]) == 1
    assert recover(t, truth, ["gather", 1, 1.24]) == 0
    assert recover(t, truth, ["gather", 0, 1.20]) == 0
    assert recover({"gt": [b, a]}, truth, ["gather", 0, 1.20]) == 1
    assert recover(t, {(a, b): ("ease", a, 0.1, 80)}, 0) == 1


def test_unavailable_vs_missed():
    assert label(0, 0, None, 0) == "unavailable"
    assert label(0, 1, 1, 0) == "typed_possible"
    assert label(0, 0, 1, 0) == "extra_possible"
    assert label(1, 0, 0, 0) == "lost"
    with pytest.raises(ValueError):
        label(1, 0, None, 0)
