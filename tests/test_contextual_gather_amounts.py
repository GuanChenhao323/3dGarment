import json
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from predict_masked_gather_amounts import masked_shape
from calibrate_seam_residuals import relations
from repair_with_contextual_amounts import counterparts, sleeve_halves


def test_mask_removes_both_edges_even_on_one_panel():
    p = {
        "name": "a",
        "verts": [[i, i * i] for i in range(7)],
        "ep": [[2, 3], [6, 3], [0, 6]],
        "edges": [["line"]] * 3,
    }
    target = (("a", 1), ("a", 2))
    key, x = masked_shape({"a": p}, target)
    moved = deepcopy(p)
    for i in (0, 3, 6):
        moved["verts"][i] = [901, -230]
    new_key, y = masked_shape({"a": moved}, target)
    assert key == new_key
    np.testing.assert_equal(x, y)
    moved["verts"][2][0] += 7
    assert not np.array_equal(masked_shape({"a": moved}, target)[1], x)


def test_bilateral_match_is_reciprocal_and_abstains_on_ambiguity():
    a = (("left_sleeve", 0), ("left_torso", 2))
    b = (("right_sleeve", 1), ("right_torso", 3))
    c = (("right_sleeve", 3), ("right_torso", 1))
    assert counterparts({a, b}) == {a: b, b: a}
    assert counterparts({a, b, c}) == {}
    shared = (("right_sleeve", 1), ("wb_front", 3))
    assert counterparts({a, shared}) == {}


def test_sleeve_amount_uses_only_other_half_of_same_sleeve():
    fronts = [["left_sleeve_f", 0], ["left_ftorso", 2]]
    back = [["left_sleeve_b", 3], ["left_btorso", 1]]
    right = [["right_sleeve_b", 3], ["right_btorso", 1]]
    geometry = {
        "stitches": [
            [*fronts, False, 320, 200],
            [*back, True, 150, 100],
            [*right, True, 200, 100],
        ]
    }
    labels = relations(
        json.dumps(
            {
                "constraints": [
                    ["gather", *fronts, 1.6],
                    ["gather", *back, 1.49],
                    ["gather", *right, 2],
                ]
            }
        )
    )
    target = tuple(map(tuple, fronts))
    for length in (260, 320, 400):
        geometry["stitches"][0][3] = length
        answer = sleeve_halves(geometry, labels)
        assert answer["sleeve_half_geometry"][target] == 1.5
        assert answer["sleeve_half_prediction"][target] == 1.49


def test_gather_transfer_requires_two_mapped_edges_and_respects_direction():
    from propagate_mirrored_gather import mirrored_edges, propagate
    from sewable.core import Constraint, ConstraintGraph
    from sewable.solver.fixtures import mirror_case

    pattern, support = mirror_case()
    edges = mirrored_edges(pattern, support)
    left = [e for e in sorted(edges) if e[0] == "front"]
    target = tuple(left[:2])
    peer = tuple(edges[e] for e in target)
    assert all(edges[b] == a for a, b in zip(target, peer, strict=True))
    graph = ConstraintGraph()
    graph.add(Constraint("gather", {"a": peer[0], "b": peer[1], "r": 1.2}, "predicted"))
    revised, change = propagate(pattern, support, graph, target, 1.4)
    assert change["old"] == graph.by_type("gather")[0].args["r"] == 1.2
    assert revised.by_type("gather")[0].args["r"] == 1.4
    assert propagate(pattern, support, graph, target[::-1], 1.4)[1] is None
    assert propagate(pattern, ConstraintGraph(), graph, target, 1.4)[1] is None


def test_corroborated_sleeve_uses_independent_seams_and_rejects_disagreement():
    from repair_with_contextual_amounts import corroborated_sleeve

    stitches = []
    declared = []
    for side, half, ratio in (
        ("left", "f", 1.7),
        ("left", "b", 1.5),
        ("right", "f", 1.7),
        ("right", "b", 1.5),
    ):
        a, b = [side + "_sleeve_" + half, 0], [side + "_" + half + "torso", 0]
        stitches.append([a, b, False, 100 * ratio, 100])
        declared.append(["gather", a, b, ratio])
    labels = relations(json.dumps({"constraints": declared}))
    target = (("left_sleeve_f", 0), ("left_ftorso", 0))
    assert corroborated_sleeve({"stitches": stitches}, labels)[target] == 1.5
    stitches[0][3] = 250
    assert corroborated_sleeve({"stitches": stitches}, labels)[target] == 1.5
    stitches[3][3] = 170
    assert target not in corroborated_sleeve({"stitches": stitches}, labels)
