import pytest
from draw_scaled_worst import intervention


def test_no_output_propagates():
    a = (None, None, None, {"worst": None, "scaled": None})
    v = intervention(*a, None, {"status": "limit"}, "worst")
    assert v["scaled"] == v["worst"] == {"status": "limit"}
    with pytest.raises(ValueError):
        intervention(*a, [1], {"status": "limit"}, "worst")
    with pytest.raises(ValueError):
        intervention(*a, None, {"status": "ok"}, "worst")
