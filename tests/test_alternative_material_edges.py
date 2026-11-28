from pathlib import Path

import numpy as np


def test_shape_response_is_independent_of_pose_and_rest_scale(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from trace_alternative_material_edges import comparison, edge_features

    flat = np.array([[0, 0], [2, 0], [5, 0], [8, 0]])
    bent = np.array([[0, 0, 0], [2, 0, 0], [2, 3, 0], [2, 6, 0]])
    x, _ = edge_features(flat, bent)
    rotated_scaled = 2 * bent[:, [2, 0, 1]] + [20, -12, 4]
    y, _ = edge_features(2 * flat, rotated_scaled)
    np.testing.assert_allclose(x["chords_per_rest_length"], y["chords_per_rest_length"])
    np.testing.assert_allclose(2 * x["chords_mm"], y["chords_mm"])
    left, right = x["chords_mm"], y["chords_mm"]
    score = comparison(
        {
            "A1": left,
            "A2": left,
            "B1": right,
            "B2": right,
            "single": left,
            "attributed_A": left,
            "attributed_B": right,
        }
    )
    assert score["separated"]
    assert score["methods"]["attributed"]["both_targets_closer_all_repeats"]
    assert not score["methods"]["single"]["paired_assignment_all_repeats"]


def test_single_output_bound_is_attained_at_the_midpoint(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from bound_ambiguous_edits import bound

    a, b = np.array([1.0, 3.0]), np.array([5.0, 7.0])
    midpoint = (a + b) / 2
    shared = bound([a], [b], midpoint, midpoint)
    assert shared["single_prediction_lower_bound"] == shared["worst_target_error"] == 2
    assert not shared["beats_single_absolute"]
    assert bound([a], [b], a, b)["beats_single_absolute"]


def test_opposite_panel_prior_excludes_curves_and_trapezoids(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from fit_parallel_panel_edits import closure

    panel = {"verts": [[0, 0], [8, 0], [9, 3], [1, 3]], "edges": [["line"]] * 4}
    assert closure(panel) == 0
    panel["verts"][2] = [11, 3]
    assert closure(panel) == 2
    panel["edges"][2] = ["quad"]
    assert closure(panel) is None
