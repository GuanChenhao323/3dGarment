import pytest

pytest.importorskip("pygarment")
from scripts.receive_sleeve_width import choose, reading_radius


@pytest.mark.parametrize("plain,gather", [(100.0, 120.0), (120.0, 100.0)])
def test_tie_bin_is_a_range_of_raw_readings(plain, gather):
    assert choose(110.0, plain, gather)[1] is None
    assert reading_radius(110.0, plain, gather) == 0
    assert reading_radius(105.0, plain, gather) == pytest.approx(2.5)
    assert choose(107.5, plain, gather)[1] is None
    assert choose(112.5, plain, gather)[1] is not None
    assert reading_radius(112.5, plain, gather) == 0


def test_rounding_boundary_differs_from_continuous_midpoint():
    assert choose(110.0, 100.0, 116.0)[1] == 1.2
    assert reading_radius(110.0, 100.0, 116.0) == pytest.approx(2.5)
    assert choose(107.49, 100.0, 116.0)[1] == 1.0
    assert choose(107.51, 100.0, 116.0)[1] == 1.2
