from itertools import product

import numpy as np
import pytest
from handle_reach import CORNERS, elevated, envelope

from sewable.core.geometry import Arc, CubicBezier, Line, QuadBezier


@pytest.mark.parametrize(
    "edge",
    [
        Line([0, 3], [40, 16]),
        QuadBezier([0, 3], [1, 15], [40, 16]),
        CubicBezier([0, 3], [1, 15], [33, 22], [40, 16]),
    ],
)
def test_nested(edge):
    c = elevated(edge)
    for t in np.linspace(0, 1, 21):
        np.testing.assert_allclose(edge.point(t), c.point(t), atol=1e-9)
    a, b, _, _ = envelope(edge, 10, 0)
    l, h, low, high = envelope(c, 10, 0)
    assert l <= a + 1e-6 and b <= h + 1e-6
    assert l <= low + 1e-8 and low - l < 1e-4
    y = [
        CubicBezier(*(np.array(c.pts) + 10 * np.vstack([*d, [0, 0]]))).length()
        for d in product(CORNERS, repeat=3)
    ]
    assert min(y) >= l - 1e-8 and abs(max(y) - high) < 1e-8


def test_arc_pinned_and_collapsible_curve():
    a = Arc([0, 0], [30, 0], 17)
    assert envelope(a, 0, 0) == [a.length()] * 4
    p = QuadBezier([0, 0], [0, 2], [1, 0])
    assert envelope(p, 10, 10)[0] < 1e-8
    with pytest.raises(ValueError):
        envelope(p, -1, 10)
