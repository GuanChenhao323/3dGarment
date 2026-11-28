import numpy as np
import pytest

from scripts.drape_muslin_coupon import planform


def test_stitch_line_reproduces_radius_under_tabletop_rotation():
    radius = 336.0
    theta = np.linspace(-0.24, 0.24, 38)
    xy = radius * np.column_stack([np.sin(theta), np.cos(theta)])
    for angle in (0, 0.7):
        a = xy @ np.array(
            [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
        )
        points = np.column_stack([a[:, 0] + 400, np.ones(len(a)), a[:, 1] - 200])
        r = planform(points)
        assert r["radius_mm"] == pytest.approx(radius, rel=1e-7)
        assert r["radial_rms_mm"] < 1e-6


def test_flat_straight_stitch_line_has_zero_curvature():
    points = np.zeros((20, 3))
    points[:, 0] = np.linspace(-90, 90, 20)
    assert planform(points)["radius_mm"] is None
    assert planform(points)["signed_curvature_per_mm"] == 0
    assert not planform(np.zeros_like(points))["available"]
