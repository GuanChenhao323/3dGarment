from pathlib import Path

import numpy as np

from sewable.core.geometry import CubicBezier, Line
from sewable.core.pattern import Panel, Pattern


def test_transplant_preserves_base_and_applies_absolute_curve_response(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from cross_native_edit_response import transplant

    def pattern(offset, change):
        xy = np.array([[0, 0], [20 + change, 3], [0, 15]], dtype=float) + offset
        curve = CubicBezier(xy[0], xy[0] + [3, 2 + change], xy[1] - [5, 3], xy[1])
        panel = Panel(
            "p",
            xy,
            [(0, 1), (1, 2), (2, 0)],
            [curve, Line(*xy[1:]), Line(xy[2], xy[0])],
        )
        return Pattern("test", {"p": panel}, [])

    base = pattern([2, -3], 1)
    first, second = pattern([0, 0], 0), pattern([0, 0], 4)
    crossed = transplant(base, first, second)
    for i in range(3):
        for t in np.linspace(0, 1, 11):
            c, b, s, f = [
                p.edge(("p", i)).point(t) for p in (crossed, base, second, first)
            ]
            np.testing.assert_allclose(c - b, s - f, atol=1e-12)
    np.testing.assert_array_equal(base.panels["p"].vertices[1], [23, 0])
