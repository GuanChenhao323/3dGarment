import pytest
from probe_internal_contacts import closest


def test_closest_gather():
    assert closest(["gather", None, None, 2.0], 100, 100) == (120.0, 60.0)
    assert closest(["seam_equal"], 30, 50) == (40.0, 40.0)


def test_closest_ease():
    op = ["ease", None, None, 0.25]
    assert closest(op, 110, 100) == (110, 100)
    assert closest(op, 90, 100) == (95, 95)
    x, y = closest(op, 130, 100)
    assert x / y == pytest.approx(1.25)
    assert 125 < x < 130 and 100 < y < 104
