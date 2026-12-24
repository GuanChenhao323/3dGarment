import numpy as np

from experiments.structure import preserve_free_knots as k
from sewable.core.geometry import CubicBezier, Line, QuadBezier
from tests.test_free_run_fit import square


def test_casteljau_preserves_points():
    for e in (
        Line((1, 2), (6, 7)),
        QuadBezier((1, 2), (1, 8), (6, 7)),
        CubicBezier((1, 2), (1, 8), (7, 3), (6, 7)),
    ):
        a, b = k.split(k.elevate(e), 0.4)
        for t in np.linspace(0, 1, 20):
            np.testing.assert_allclose(
                CubicBezier(*a).point(t), e.point(t * 0.4), atol=1e-8
            )
            np.testing.assert_allclose(
                CubicBezier(*b).point(t), e.point(0.4 + t * 0.6), atol=1e-8
            )


def test_corner_matching_and_sewing():
    np.testing.assert_allclose(k.additions([2.0, 3.0], [1.0, 1.0, 3.0], "donor"), [0.2])
    assert k.additions([2.0, 3.0], [3.0], "donor") == []
    p = square()
    for m in ("donor", "uniform", "longest"):
        data = k.predict(p, p, [["x", [1], [1.0, 2.0, 3.0]]], m)
        assert data["added"] == 2
        changed = k.fit.rebuild(p, data["patches"])
        assert changed.stitches[0].b == ("x", 4)
        assert changed.panels["x"].is_loop()
