import pytest
from local_request_conflict import conflict_type, local_fit


def test_role_and_direction():
    a, b = ("left", 1), ("right", 1)
    key = (a, b)
    one = ["gather", a, b, 1.25]
    other = ["gather", b, a, 1.25]
    equal = ["seam_equal", b, a]
    ease = ["ease", a, b, 0.25]
    box = [(90, 160), (90, 160)]
    for op in (one, other, equal, ease):
        assert local_fit(key, box, [op])
    assert local_fit(key, box, [one, ease])
    assert not local_fit(key, box, [other, ease])
    assert not local_fit(key, box, [one, other])
    assert not local_fit(key, box, [one, equal])
    assert conflict_type(one, other) == "direction"
    assert conflict_type(one, equal) == "missed"
    assert conflict_type(equal, one) == "extra"
    with pytest.raises(ValueError):
        local_fit(key, box, [["seam_equal", a, a]])


def test_overlapping_different_ratios():
    a, b = ("p", 1), ("q", 0)
    small = ["gather", a, b, 1.2]
    large = ["gather", a, b, 1.5]
    assert conflict_type(small, large) == "amount"
    assert local_fit((a, b), [(36, 36), (27, 27)], [small, large])
    assert not local_fit((a, b), [(37, 40), (24, 32)], [small, large])
