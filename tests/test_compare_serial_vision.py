import pytest
from compare_serial_vision import combine, outcome


def test_stable_geometry_must_also_pass_t2():
    src = {
        "stable_cut": 1,
        "directed": 1,
        "complete": 1,
        "valid": 1,
        "strict": 0,
        "t2": 0,
        "exact": 1,
    }
    assert outcome(src)["verified"] == 0
    assert outcome({**src, "strict": 1, "t2": 1})["exact_verified"] == 1
    assert outcome({**src, "strict": 1, "t2": 1, "exact": 0})["verified"] == 1
    with pytest.raises(ValueError):
        outcome({**src, "directed": 0})


def test_support_change_rejected():
    with pytest.raises(ValueError):
        combine({"rank": 1, "unseen": 0}, {"rank": 1, "unseen": 1})
