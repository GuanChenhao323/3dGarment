from pathlib import Path

import numpy as np


def test_directional_residuals_and_ease_interval(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from learn_paired_panel_repairs import residuals

    a, b = ["front", 0], ["back", 1]
    gather = ["gather", a, b, 2.0]
    assert residuals(gather, a, 120, 60) == (0, 0)
    assert residuals(gather, b, 67, 120) == (-7, 14)
    ease = ["ease", a, b, 0.10]
    assert residuals(ease, a, 105, 100) == (0, 0)
    np.testing.assert_allclose(residuals(ease, a, 121, 100), (-11, 10))


def test_bezier_slots_are_displaced_once_and_bounded(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from learn_paired_panel_repairs import coordinates, features, proposed

    from sewable.core.pattern import Pattern
    from sewable.gen.schema import _decode_panel

    spec = {
        "name": "panel",
        "verts": [[0, 0], [50, 0], [50, 50], [0, 50]],
        "edges": [["cubic", [9, 2], [-9, 2]], ["quad", [5, 1]], ["line"], ["line"]],
    }
    geometry = {"panels": [spec], "stitches": []}
    panel = _decode_panel(spec, [], 0)
    raw = Pattern("curved", {"panel": panel}, [])
    ((name, key, xy, x, _),) = features(geometry, {})
    np.testing.assert_array_equal(coordinates(spec)[4:], [[9, 2], [41, 2], [55, 26]])
    shift = np.tile([6.0, 8.0], len(xy))
    model = {key: {"intent": (np.zeros((len(x), len(shift))), shift)}}
    changed, info = proposed(raw, geometry, {}, model, "intent")
    expected = xy + [3, 4]
    result = changed.panels[name]
    np.testing.assert_array_equal(result.vertices, expected[:4])
    np.testing.assert_array_equal(result.edges[0].pts[1:3], expected[4:6])
    np.testing.assert_array_equal(result.edges[1].pts[1], expected[6])
    np.testing.assert_array_equal(raw.panels[name].vertices, xy[:4])
    assert not info["degenerate"] and info["proposed_max_mm"] == 5
