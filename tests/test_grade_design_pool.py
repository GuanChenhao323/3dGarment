import pytest
from grade_design_pool import ALL, PAIRS, sizes


def test_spurious_shrink_is_retained():
    assert sizes(90, 100) == {"perim_ppm": 900000, "size_err_ppm": 100000}
    assert sizes(110, 100)["size_err_ppm"] == 100000
    assert sizes(0, 100)["perim_ppm"] == 0
    with pytest.raises(ValueError):
        sizes(20, 0)


def test_planned_contrasts():
    assert PAIRS[0] == ("worst", "seam")
    assert len(set(PAIRS)) == len(PAIRS)
    assert set(ALL) == {k for pair in PAIRS for k in pair}
