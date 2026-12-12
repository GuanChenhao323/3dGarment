import pytest
from check_boundary_quadrature import integral

from sewable.core.geometry import CubicBezier, Line, QuadBezier


def test_speed_integral_handles_direction_changes():
    assert integral(QuadBezier([0, 0], [10, 0], [0, 0])) == pytest.approx(10.0)
    assert integral(CubicBezier([0, 0], [10, 0], [10, 0], [0, 0])) == pytest.approx(
        15.0
    )
    assert integral(Line([0, 0], [3, 4])) == pytest.approx(5.0)
