import pytest

from experiments.structure.order_ranges import bounds, discrepancy


def test_permitted_ranges():
    r = ("ease", True, 0.08, 200.0)
    assert discrepancy(r, ("seam_equal", False, None, None)) == pytest.approx(
        {"gap": 0, "upper": 16, "hausdorff": 16}
    )
    assert discrepancy(r, ("gather", True, 1.08, None)) == pytest.approx(
        {"gap": 0, "upper": 0, "hausdorff": 16}
    )
    assert discrepancy(r, ("gather", True, 1.12, None)) == pytest.approx(
        {"gap": 8, "upper": 8, "hausdorff": 24}
    )


def test_side_and_scale():
    assert bounds(("ease", False, 0.25, None)) == pytest.approx((0.8, 1))
    assert bounds(("gather", False, 1.25, None)) == pytest.approx((0.8, 0.8))
    with pytest.raises(ValueError):
        discrepancy(("ease", False, 0.02, 100.0), ("seam_equal", True, None, None))


def test_zero_allowance_is_a_point_interval():
    assert bounds(("ease", True, 0.0, 81.0)) == (1.0, 1.0)
    assert bounds(("ease", False, 0.0, 81.0)) == (1.0, 1.0)
    with pytest.raises(ValueError):
        bounds(("ease", True, -0.01, 81.0))
    with pytest.raises(ValueError):
        bounds(("gather", True, 0.0, 81.0))
