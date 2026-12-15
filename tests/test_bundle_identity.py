import numpy as np
import pytest
from cost_bundle_identity import assign

from tests.test_contact_guidance_tables import index


def test_identity_preserves_rectangular_cardinality():
    matrix = np.array([[0, 2, 7], [1, 8, 2]])
    a, b, n = assign(matrix, ["front", "sleeve"], ["back", "front", "collar"])
    assert n == 1
    assert a == [(0, 0), (1, 2)]
    assert b == [(0, 1), (1, 0)]
    a, b, n = assign(matrix.T, ["back", "front", "collar"], ["front", "sleeve"])
    assert b == [(0, 1), (1, 0)]
    assert len(a) == len(b) == 2
    with pytest.raises(ValueError):
        assign(matrix, ["a", "a"], ["a", "b", "c"])


def test_retained_identity_table():
    q = index("bundles_identity_scores", "support")
    a = q["all",]
    claims = index("bundles_claims_scores", "support", "method")
    for (tag,), r in q.items():
        assert r["old"] + r["gain"] - r["loss"] == r["new"] <= r["n"]
        assert r["gain_le_one"] <= r["gain_le_three"] <= r["gain"]
        assert r["gain"] + r["loss"] <= r["affected"] <= r["n"]
        assert r["locked"] <= r["panels"] and r["excess_um"] >= 0
        if tag in ("all", "unseen", "new_graph"):
            c = claims[tag, "predicted"]
            assert c["complete"] == r["old"] and c["all_match"] == r["before"]
    for k, v in a.items():
        if k != "support":
            assert v == q["correct_roster",][k] + q["wrong_roster",][k]
    assert q["gained",]["n"] == a["gain"]
    known = index("bundles_correspondence_scores", "support")["all",]
    assert q["named_exact",]["after"] == known["named_match"]
    assert q["named_exact",]["new"] == known["named_complete"]
