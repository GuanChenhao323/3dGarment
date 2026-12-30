import numpy as np

from experiments.structure import panel_distance_audit as a


def test_segment_interior_corners_and_repeated_points():
    p = np.array([[0.0, 0.0], [0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]])
    assert a.to_segments(np.array([[5.0, 3.0], [0.0, 0.0], [13.0, 14.0]]), p) == 8 / 3
    np.testing.assert_allclose(a.support(p), a.support(p + 20), atol=1e-9)
    assert a.to_segments(p, p) == 0


def test_margin_sign():
    t = [{"support": np.array([x])} for x in (0.0, 5.0)]
    assert a.gap(t, t, "support") == 5.0
    assert a.gap(t[::-1], t, "support") == -5.0
    assert a.gap(t, t[:1] * 2, "support") == 0.0
