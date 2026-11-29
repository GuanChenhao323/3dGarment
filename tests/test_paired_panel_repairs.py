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

    gated, _ = proposed(raw, geometry, {}, model, "intent", {(name, 1)})
    selected = gated.panels[name]
    np.testing.assert_array_equal(selected.vertices[[0, 3]], xy[[0, 3]])
    np.testing.assert_array_equal(selected.vertices[[1, 2]], expected[[1, 2]])
    np.testing.assert_array_equal(selected.edges[0].pts[1:3], xy[4:6])
    np.testing.assert_array_equal(selected.edges[1].pts[1], expected[6])


def test_gate_measures_residual_on_folded_side(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from compare_visible_repairs import pair
    from learn_paired_panel_repairs import implicated_edges

    a, b = ["front", 1], ["back", 2]
    labels = {pair(a, b): [["gather", a, b, 2.0]]}
    for length, expected in ((126, set()), (128, {tuple(a), tuple(b)})):
        geometry = {"stitches": [[b, a, None, 60, length]]}
        assert implicated_edges(geometry, labels) == expected


def test_permuted_support_matches_count_in_each_slot_kind(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from learn_paired_panel_repairs import shuffle_slots

    mask = np.asarray([True, False, False, True, False, True, True, False, False])
    shuffled = shuffle_slots(mask, 5, "garment", "panel")
    np.testing.assert_array_equal(shuffled, shuffle_slots(mask, 5, "garment", "panel"))
    assert shuffled[:5].sum() == mask[:5].sum()
    assert shuffled[5:].sum() == mask[5:].sum()


def test_training_twins_calibrate_direction_with_and_without_intent(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from calibrate_repair_displacements import bins, scales

    step = np.array([[2.0, 0.0], [0.0, 2.0]])
    stats = np.zeros((15, 2, 2))
    idx = bins(step)[0]
    stats[idx, 0] = [0, 1000]
    stats[idx, 1] = [1000, 1000]
    scale = scales(stats)
    np.testing.assert_allclose(scale(step, None), 0.5)
    a, b = scale(step, np.array([False, True]))
    assert 0 <= a < 0.02 and 0.98 < b <= 1
