from pathlib import Path

import numpy as np

from sewable.core.geometry import CubicBezier, Line
from sewable.core.pattern import Panel, Pattern


def test_target_panel_cross_preserves_both_complementary_outlines(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from cross_target_panel_bases import MIXED, combine

    def document(value):
        return {
            "properties": {"units_in_meter": 100},
            "pattern": {
                "panels": {
                    k: {"vertices": [[value, 0]]} for k in ("front", "back", "waist")
                },
                "stitches": [],
            },
        }

    clean, repaired = document(0), document(2)
    cases = [combine(clean, repaired, {"front", "back"}, mode) for mode in MIXED]
    groups = [
        [p["vertices"][0][0] for p in doc["pattern"]["panels"].values()]
        for doc in cases
    ]
    assert groups == [[2, 2, 0], [0, 0, 2]]
    assert clean == document(0) and repaired == document(2)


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
