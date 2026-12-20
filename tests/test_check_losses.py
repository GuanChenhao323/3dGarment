import pytest
from audit_check_losses import reason


def test_classify_distinct_donor_and_value():
    a, b = ("p", 1), ("q", 3)
    x = ("ease", a, b, 0.1)
    assert reason(x, x) == "same"
    assert reason(x, ("ease", b, a, 0.2)) == "direction"
    assert reason(x, ("ease", a, b, 0.2)) == "value"
    assert reason(x, ("seam_equal", b, a)) == "type"
    assert reason(("seam_equal", a, b), ("seam_equal", b, a)) == "same"
    with pytest.raises(ValueError):
        reason(x, ("ease", a, a, 0.1))
