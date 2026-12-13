import pytest
from draw_amount_text import revise
from grade_amount_text import mm_error


def test_amount_only_policy():
    c = [0, ["gather", 1, 1.1], ["gather", 0, 1.6]]
    assert revise(c, [1.4, 2]) == [0, ["gather", 1, 1.4], ["gather", 0, 2]]
    assert c[1][2] == 1.1
    with pytest.raises(ValueError):
        revise(c, [1.3])


def test_reference_donor_scale():
    assert mm_error(180, 1.5, 2) == pytest.approx(30)
    assert mm_error(180, 2, 2) == 0
