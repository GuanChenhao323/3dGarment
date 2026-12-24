from types import SimpleNamespace

import numpy as np
import pytest

from experiments.structure import paired8_panel_switch as s


def test_different_order_same_total():
    z = s.contributions([4, 2, 3, 2], 10)
    np.testing.assert_allclose(z, [-0.4, -0.2, -0.2, 0, -0.3, -0.1, -0.4])
    w = s.contributions([2, 3, 2, 4], 10)
    np.testing.assert_allclose(w[:4], [0.2, 0.4, 0, 0.2])
    np.testing.assert_allclose(w[4:], -z[4:])
    assert s.contributions([3, 3, 2, 2], 8)[4] == 0


def test_crossed_orientation(monkeypatch):
    def shape(a, b, t):
        return SimpleNamespace(
            panels={a: a, b: b}, stitches=[SimpleNamespace(a=(a, 0), b=(b, 0), flip=t)]
        )

    monkeypatch.setattr(s.prev.prev.metrics, "match_edges", lambda x, y: {0: 0})
    p, g = shape("x", "y", 1), shape("a", "b", 0)
    panels = {"x": "a", "y": "b"}
    assert s.crossed(p, g, panels) == [1, 0]
    assert s.crossed(p, g, {"x": "a"}) == [0, 0]
    with pytest.raises(ValueError):
        s.crossed(p, g, panels, [{"gt": [["b", 0], ["a", 0]]}])
