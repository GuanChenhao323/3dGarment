import json

import pytest
from audit_bridge_addresses import diagnose
from rematch_coupled_images import changes
from summarize_coupled_images import check

A, B, C, D = [[a, 0] for a in "abcd"]
STITCHES = [[A, B, 0], [C, D, 1]]


def classify(*ops):
    return diagnose(json.dumps({"constraints": ops}), STITCHES)


def test_address_and_count_separate():
    good = classify(["seam_equal", B, A], ["gather", C, D, 1.5])
    assert not good["address_issue"] and good["count_and_value_ok"]
    wrong = classify(["seam_equal", A, B], ["seam_equal", B, A])
    assert wrong["duplicate"] and wrong["absent"] and wrong["address_only"]
    missing = classify(["ease", A, C, 0.05])
    assert (
        missing["off_graph"] and missing["wrong_count"] and not missing["address_only"]
    )
    assert diagnose("{", STITCHES)["invalid_json"]


def test_value_check_separate_from_addresses():
    bad = classify(["ease", A, B, 0.8], ["gather", C, D, 0.2])
    assert bad["invalid_value"] and not bad["address_issue"]


def test_stitch_identity_is_direction_sensitive():
    def links(vals):
        return [{"stitch": i, "gt": v} for i, v in enumerate(vals)]

    a, b = [A, B], [C, D]
    assert changes(links([a, b, None, a]), links([a, None, b, a[::-1]])) == {
        "post_matched": 3,
        "same_match": 1,
        "lost": 1,
        "gained": 1,
        "reassigned": 1,
    }


def test_rejection_cannot_be_success():
    r = dict.fromkeys(
        [
            "valid",
            "drawing_failed",
            "rejected",
            "solver_failed",
            "directed",
            "ceiling",
            "complete",
            "cut_directed",
            "t1_fail",
            "motion_um",
            "drawing_max",
            "t2",
        ],
        0,
    )
    r["rejected"] = 1
    check(r)
    with pytest.raises(ValueError):
        check({**r, "t2": 1})


def test_reuse_is_not_a_duplicate_pair():
    from audit_bridge_connectivity import reuse, shared_gate

    assert reuse(STITCHES) == 0
    graph = [[A, B, 0], [A, D, 1]]
    assert reuse(graph) == 1
    assert not diagnose(
        json.dumps({"constraints": [["seam_equal", A, B], ["seam_equal", A, D]]}), graph
    )["address_issue"]
    data = [
        {"rank": i, "arm": m, "t2": "1"} for i in (1, 2) for m in ("raw", "predicted")
    ]
    gated = shared_gate(data, {1})
    assert [r["t2"] for r in gated] == ["0", "0", "1", "1"]
    assert data[0]["t2"] == "1"


def test_split_shared_address_needs_correct_order_and_flip():
    from audit_bridge_subdivision import compare

    a, b = {"p": 3, "q": 4}, {"p": 4, "q": 4}
    s = [(("p", 0), ("q", 0), 0), (("p", 0), ("q", 1), 1)]
    g = [(("p", 1), ("q", 0), 0), (("p", 0), ("q", 1), 1)]
    counts = compare(a, s, b, g)
    assert counts["tested_orders"] == 2 and counts["valid_orders"] == 1
    assert not compare(a, s, b, [(x, y, 0) for x, y, f in g])["possible"]
    assert not compare(a, s, a, g)["tested_orders"]
