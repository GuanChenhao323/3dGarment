import sys
from pathlib import Path

import numpy as np
import pytest

from sewable.core.geometry import Arc, CubicBezier, Line, QuadBezier

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from seam_reach import floor_error, length_interval, min_chord


def test_chord_extrema():
    assert min_chord([3, -4], 7) == 0
    assert min_chord([-10, -3], 4) == pytest.approx(np.hypot(6, 3))
    assert min_chord([-10, 8], 4) == pytest.approx(14 / np.sqrt(2))
    assert length_interval(Line([0, 0], [50, 0]), 10, 10) == pytest.approx((30, 70))
    with pytest.raises(TypeError):
        length_interval(Arc([0, 0], [20, 0], 15), 10, 0)


def test_direction_and_overlapping_intervals():
    a = (120, 150)
    b = (91, 97)
    assert floor_error(["seam_equal"], a, b) == 23
    assert floor_error(["ease", 0, 0, 0.25], a, b) == 0
    assert floor_error(["ease", 0, 0, 0.25], b, a) == 23
    assert floor_error(["gather", 0, 0, 2], a, b) == 16
    assert floor_error(["gather", 0, 0, 2], b, a) == 71.5


def test_bezier_envelope():
    rng = np.random.default_rng(171)
    for cls, n in [(QuadBezier, 3), (CubicBezier, 4)]:
        for _ in range(15):
            e = cls(*rng.normal(0, 40, (n, 2)))
            pts = np.array(e.pts)
            for ra, rb in ((0, 10), (10, 0), (10, 10)):
                lo, hi = length_interval(e, ra, rb)
                np.testing.assert_array_equal(e.pts, pts)
                for _ in range(30):
                    trial = e.copy()
                    for i, r in [(0, ra), (-1, rb)]:
                        u = rng.normal(size=2)
                        trial.pts[i] = pts[i] + u * r * rng.random() / sum(abs(u))
                    assert lo - 1e-7 <= trial.length() <= hi + 1e-7
