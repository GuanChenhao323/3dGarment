import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from learn_paired_panel_repairs import coordinates
from repair_single_endpoint import candidate, guarded_proposal
from test_endpoint_orientation import move_vertex
from sewable.core.geometry import Line
from sewable.core.pattern import Panel, Pattern, Stitch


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


def test_higher_ranked_endpoint_is_rejected_when_it_breaks_a_neighbor():
    panels = {}
    for name, width in (("a", 20), ("b", 12), ("c", 20)):
        xy = np.array([[0, 0], [width, 0], [2 * width, 0], [0, 10]], dtype=float)
        ends = [(i, (i + 1) % 4) for i in range(4)]
        panels[name] = Panel(name, xy, ends, [Line(xy[i], xy[j]) for i, j in ends])
    target = (("a", 0), ("b", 0))
    protected = (("a", 1), ("c", 0))
    raw = Pattern("test", panels, [Stitch(*target), Stitch(*protected)])
    labels = {k: [["seam_equal", *k]] for k in (target, protected)}
    proposals = [
        ("a", 1, -1, np.array([-8, 0]), 8, 2),
        ("b", 1, -1, np.array([8, 0]), 8, 1),
    ]
    solved, bad = guarded_proposal(raw, [(target, proposals)], labels, True)
    assert not bad
    assert solved.edge(("b", 0)).length() == solved.edge(("a", 0)).length() == 20
    assert solved.edge(("a", 1)).length() == solved.edge(("c", 0)).length() == 20
    assert raw.edge(("b", 0)).length() == 12
