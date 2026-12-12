import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from decode_image_incidence import Decoder
from fit_image_incidence import factors


def dummy(x, y, i=0):
    return {
        "meta": {},
        "panels": [
            {"name": k, "verts": [[0, 0], [1, 0], [0, 1]], "edges": [["line"]] * 3}
            for k in (x, y)
        ],
        "stitches": [[[x, i], [y, 0], 1]],
    }


def test_recompose_and_remove_dangling_panel():
    training = [dummy("a", "b"), dummy("c", "d"), dummy("c", "e")]
    d = Decoder(sorted({k for g in training for k in factors(g)}))
    prob = np.array(
        [
            0.01 if "e" in k and k[0] == "seam" else 0.86 if "e" in k else 0.98
            for k in d.v
        ]
    )
    scores = d.scores(prob)
    seq = d.graph(d.sequential(scores), "sequential")
    joint = d.graph(d.joint(scores), "joint")
    assert seq["unpaired"] == 1
    assert sorted(joint["sizes"]) == list("abcd")
    assert joint["unpaired"] == 0 and len(joint["stitches"]) == 2


def test_each_edge_consumed_once():
    obj = dummy("x", "y")
    obj["stitches"] *= 2
    with pytest.raises(ValueError):
        factors(obj)
    obj = dummy("x", "y", 4)
    with pytest.raises(ValueError):
        factors(obj)


def test_free_slot_and_fixed_flip():
    d = Decoder(factors(dummy("x", "y", 1)))
    for p, status in [(0.0, "empty"), (0.99, "ok")]:
        row = d.graph(d.joint(d.scores(np.full(len(d.v), p))), "joint")
        assert row["status"] == status
        if p:
            assert row["stitches"] == [[["x", 1], ["y", 0], 1]]


def test_structural_score_invariant_to_names_and_sensitive_to_flip():
    from score_image_incidence import grade
    from stitch_topology import Inventory, structure

    train = dummy("x", "y")
    gt = dummy("a", "b")
    inventory = Inventory()
    inventory.add(structure(train))
    vocab = set(factors(train))
    g = {"sizes": {"x": 3, "y": 3}, "stitches": train["stitches"], "status": "ok"}
    s = grade(inventory, gt, g, vocab)
    assert s["exact"] == 1 and s["tp"] == 0 and s["supported"] == 0
    g["stitches"][0][-1] = 0
    s = grade(inventory, gt, g, vocab)
    assert s["exact"] == 0 and s["novel"] == 1
    assert grade(inventory, gt, {"status": "search_failed"}, vocab)["valid"] == 0


def test_panel_blends_coordinates_and_votes_for_curve_kind():
    import json

    from draw_image_incidence import edge, panel

    candidates = []
    for h in [10, 20]:
        candidates.append(
            json.dumps(
                {
                    "verts": [[0, 0], [10, 0], [0, h]],
                    "edges": [["line"], ["quad", [0, h]], ["arc", float(h)]],
                    "place": [0, 0, 0, 0, 0, 0],
                }
            )
        )
    shape = panel("a", candidates, np.array([0.0, 0.0]))
    assert shape["verts"][-1] == [0, 15]
    assert shape["edges"] == [["line"], ["quad", [0, 15]], ["arc", 15.0]]
    assert edge([["arc", 3.0], ["arc", -3.0]], [1, 1]) == ["line"]


def test_training_coactivation_is_exact_and_preserves_retrieval():
    from tie_image_incidence import equalities, obeys

    x = np.array([[1, 1, 1, 0], [0, 0, 1, 1], [1, 1, 0, 0]])
    tie = equalities(x)
    assert tie.shape == (1, 4)
    assert all(obeys(np.flatnonzero(r), tie) for r in x)
    assert not obeys([1, 2, 3], tie)
    assert obeys([0, 1, 3], tie)
    assert equalities(np.eye(3)).shape == (0, 3)
