import pytest
from grade_gather_span import dimensions


def test_paired_denominator_and_units():
    a = {
        "modal": False,
        "errors": {"base": [-10, 2], "span": [-6, -4], "contrast": [2, -3]},
    }
    b = {"modal": False, "errors": {"base": [9, 0], "span": [8, 0]}}
    v = dimensions([{"rank": 1, "items": [a, b]}])
    assert v[0]["paired"] == 2 and v[0]["delta_um"] == -2500 and v[0]["designs"] == 1
    assert v[1]["delta_um"] == 1000
    assert v[2]["missing"] == 1 and v[2]["delta_um"] == -8000
    with pytest.raises(ValueError):
        dimensions([{"rank": 1, "items": [b]}])
