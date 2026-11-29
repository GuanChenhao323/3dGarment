import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from learn_paired_panel_repairs import coordinates
from repair_single_endpoint import candidate
from test_endpoint_orientation import move_vertex
from sewable.core.geometry import Line


def test_either_tip_can_shorten_a_line_without_crossing_or_mutating_it():
    edge = Line([0, 0], [12, 0])
    np.testing.assert_allclose(candidate(edge, 0, -4, 10), [4, 0])
    np.testing.assert_allclose(candidate(edge, -1, -4, 10), [-4, 0])
    np.testing.assert_allclose(candidate(edge, -1, 25, 10), [10, 0])
    np.testing.assert_allclose(candidate(edge, -1, -30, 20), [-10.8, 0])
    np.testing.assert_equal(edge.end, [12, 0])


def test_counterbalanced_fault_keeps_absolute_curve_controls():
    panel = {
        "name": "p",
        "verts": [[0, 0], [20, 0], [20, 20]],
        "edges": [["line"], ["cubic", [3, 2], [2, 3]], ["quad", [2, 3]]],
    }
    ref = coordinates(panel)
    for tip, j in (("end", 1), ("start", 0)):
        q = move_vertex({"panels": [panel]}, ("p", 0), tip, 8)
        delta = coordinates(q["panels"][0]) - ref
        np.testing.assert_equal(delta[j], [8 if tip == "end" else -8, 0])
        np.testing.assert_equal(np.delete(delta, j, axis=0), 0)
