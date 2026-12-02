from scripts.bound_pattern_contour_distance import edge_bounds
from sewable.core.geometry import CubicBezier, Line


def test_reparameterized_straight_cubic_and_normal_displacement():
    a = CubicBezier([0, 0], [20, 0], [80, 0], [100, 0])
    for displacement in (0, 3, 4):
        b = CubicBezier(*[[x, displacement] for x in (0, 40, 95, 100)])
        low, high = edge_bounds(a, b, radius=0.025, current=0)
        assert low <= displacement <= high
        assert high - low < 0.06


def test_curve_interior_can_exceed_three_mm_with_identical_endpoints():
    a = CubicBezier([0, 0], [20, 0], [80, 0], [100, 0])
    b = CubicBezier([0, 0], [20, 5], [80, 5], [100, 0])
    # The displacement is 15t(1-t), with its maximum halfway along the edge.
    low, high = edge_bounds(a, b, radius=0.025, current=0)
    assert 3 < low <= 3.75 <= high
    assert high - low < 0.06


def test_endpoints_retain_their_sewing_correspondence():
    a = Line([0, 0], [12, 0])
    b = Line([12, 0], [0, 0])
    assert edge_bounds(a, b, radius=0.12, current=0) == (12, 12)
