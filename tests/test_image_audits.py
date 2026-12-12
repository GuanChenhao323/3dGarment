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
        ["valid", "drawing_failed", "rejected", "solver_failed", "directed", "ceiling", "complete", "cut_directed", "t1_fail", "motion_um", "drawing_max", "t2"],
        0,
    )
    r["rejected"] = 1
    check(r)
    with pytest.raises(ValueError):
        check({**r, "t2": 1})
