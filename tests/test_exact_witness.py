"""Guard the reference-only contour intervention."""

import pytest
from draw_exact_witness import direct_stream, exact_actions, matched
from stitch_topology import structure


def test_pair_by_counts_without_replacement():
    x = [(1, 1), (3, 3), (2, 2), (1, 2), (99, 99)]
    assert matched(x, [True, True, False, False, False]) == [(1, 4), (2, 3)]
    with pytest.raises(ValueError):
        matched(x, [True] * 4 + [False])


def test_no_reference_values_in_actions():
    obj = {
        "meta": {},
        "panels": [
            {"name": "b", "verts": [0] * 4, "edges": [0] * 4},
            {"name": "a", "verts": [0] * 3, "edges": [0] * 3},
        ],
        "stitches": [[["b", 1], ["a", 2], 1, 23], [["b", 3], ["b", 0], 0, 0]],
    }
    t = structure(obj)
    tokens = direct_stream(t)
    obj["stitches"][0][3] = 100
    obj["panels"][0]["verts"][0] = 111
    obj["panels"][1]["edges"][0] = 42
    assert direct_stream(structure(obj)) == tokens
    proof = {"status": "feasible", "replay": {"exact": 1}, "actions": tokens}
    assert exact_actions(t, proof) == tokens
    obj["stitches"][0][2] = 0
    with pytest.raises(ValueError, match="Changed witness"):
        exact_actions(structure(obj), proof)
    assert exact_actions(t, {"status": "infeasible"}) is None
