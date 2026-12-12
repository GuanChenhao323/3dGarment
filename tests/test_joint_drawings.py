import pytest
from audit_image_edit_targets import target


def test_gather_target_uses_reference_side_and_value():
    a, b = ["p", 0], ["q", 2]
    proposal = ["gather", a, b, 1.1]
    ref = ["gather", a, b, 1.25]
    assert target([], proposal) == ("unmatched", None)
    assert target([["seam_equal", a, b]], proposal) == ("wrong", None)
    assert target([["gather", b, a, 1.25]], proposal) == ("wrong", None)
    assert target([ref], proposal) == ("correct", ref)


def test_rejected_boundary_stays_in_paired_denominator():
    pytest.importorskip("torch")
    from evaluate_joint_drawings import ARMS, KEYS, compute, summarize

    bad = {"rank": 2, "status": "search_failed"}
    with pytest.raises(ValueError):
        compute(1, bad, bad, None, None)
    rejected = compute(2, bad, bad, None, None)
    assert rejected["outcome"] == "search_failed"
    ok = {
        arm: dict(dict.fromkeys(KEYS, 0), valid=1, t2=1, iou_ppm=800000, cd_um=1500)
        for arm in ARMS
    }
    rows = [
        {"unseen": 0, "rerank": ok, "conditional": ok},
        {"unseen": 1, "rerank": ok, "conditional": rejected["scores"]},
    ]
    totals, effects = summarize(rows)
    for x in totals:
        if x["arm"] == "conditional" and x["support"] == "total":
            assert (x["n"], x["valid"], x["t2"], x["iou_ppm"], x["cd_um"]) == (
                2,
                1,
                1,
                400000,
                1500,
            )
        if x["arm"] == "conditional" and x["support"] == "unseen":
            assert x["cd_um"] == ""
    t2 = [
        x
        for x in effects
        if x["support"] == "total" and x["control"] == "rerank" and x["metric"] == "t2"
    ]
    assert len(t2) == len(ARMS)
    assert all(
        (x["higher"], x["lower"], x["tied"], x["ppm"]) == (0, 1, 1, -500000) for x in t2
    )
