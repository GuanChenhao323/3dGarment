import pytest

from experiments.structure import exchange_harms as m


def test_events():
    assert m.status(True, False, True) == ("harm", "emitted")
    assert m.status(False, False, True) == ("repair", "procedure")
    assert m.status(False, True, True) == ("repair", "both")
    assert m.status(True, True, True) is None


def test_signatures():
    a, b = ["p", 0], ["p", 1]
    assert m.signature(["seam_equal", a, b]) == m.signature(["seam_equal", b, a])
    assert m.signature(["ease", a, b, 0.05]) != m.signature(["ease", b, a, 0.05])


def test_shared_motion():
    idx = {1: {0, 1}, 2: {0}}
    assert m.motion(0, {1, 2}, idx, {1}, {1}) == (1, 1)
    with pytest.raises(ValueError):
        m.motion(0, {1, 2}, idx, {1, 2}, {1})
    assert m.motion(0, {1, 2}, idx, {2}, {0}) == (0, 0)


def test_priority_and_rematch():
    r = {"n": 10, "both_type": 4, "valid_alert": 5, "raw": 6}
    assert m.priority(r) == "raw"
    assert m.priority({**r, "valid_alert": 6}) == "valid_alert"
    assert m.correspondence(
        {"a": {"owner": "b"}, "b": {"correspondence": [1]}}, "a"
    ) == [1]
    assert not m.stable({"stitch": 1, "gt": [1]}, {"stitch": 1, "gt": None})
