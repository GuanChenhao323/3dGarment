import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from diagnose_repair_directions import oracle_steps
from probe_collapsed_seams import reopen


def test_projection_and_cap_separate_direction_from_range():
    truth = np.array([[0.0, 0.0], [10.0, 0.0], [-2.0, 2.0], [1.0, 3.0]])
    proposal = np.array([[1.0, 1.0], [4.0, 0.0], [1.0, 0.0], [4.0, 0.0]])
    s = oracle_steps(truth, proposal, True)
    np.testing.assert_equal(s["exact_ray_scale"], [[0, 0], [4, 0], [0, 0], [1, 0]])
    np.testing.assert_equal(s["exact_direction_all"][1], [5, 0])
    np.testing.assert_equal(s["exact_distance_on_predicted_ray"][1], [5, 0])
    np.testing.assert_equal(s["exact_distance_on_predicted_ray"][2], [0, 0])
    np.testing.assert_allclose(
        np.linalg.norm(s["exact_heading_with_predicted_budget"][2]), 1
    )
    np.testing.assert_equal(s["exact_support"][0], [0, 0])
    uncovered = oracle_steps(truth, np.zeros_like(proposal), False)
    np.testing.assert_equal(uncovered["exact_direction_covered"], 0)
    np.testing.assert_equal(uncovered["exact_slots"], truth)


def test_sub_grid_reopening_preserves_midpoint_connectivity_and_input():
    panel = {
        "vertices": [[0, 0], [1, 0], [1, 0], [1, 1], [0, 1]],
        "edges": [{"endpoints": [i, (i + 1) % 5]} for i in range(5)],
    }
    spec = {"properties": {"units_in_meter": 100}, "pattern": {"panels": {"p": panel}}}
    fixed, changed = reopen(spec, 0.5)
    assert changed == [("p", 1)]
    q = fixed["pattern"]["panels"]["p"]
    assert q["edges"] == panel["edges"] and panel["vertices"][1] == panel["vertices"][2]
    a, b = np.asarray(q["vertices"])[1:3]
    np.testing.assert_allclose((a + b) / 2, [1, 0])
    np.testing.assert_allclose(np.linalg.norm(a - b) * 10, 0.5)
    assert np.all(b > a)
