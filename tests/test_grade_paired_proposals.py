import pytest

from experiments.structure import grade_paired_proposals as g


def test_ready_tie_and_no_answer():
    a = {
        "values": [{"joint": 0}, {"joint": 1}],
        "ready": [1, 1],
        "pick": {"spatial": 0},
    }
    b = {**a, "ready": [0, 1], "pick": {"spatial": 1}}
    s = g.overlap([a, b], "joint")
    assert s["tie_ready"] == s["miss"] == 1 and s["union"] == 2
    with pytest.raises(ValueError):
        g.overlap([{**a, "ready": [0, 1]}], "joint")


def test_holding_selection_fixed():
    x = {
        "predicted": {
            "values": [dict.fromkeys(g.FIELDS, n) for n in (0, 1)],
            "pick": {"spatial": 1},
        },
        "lookup": {"pick": {"spatial": 0}},
    }
    r = [{"pairs": {"learned": x}}]
    assert g.choose(r, "learned", "predicted", "spatial")[1]["joint"][0] == 1
    assert g.choose(r, "learned", "predicted", "spatial", "lookup")[1]["joint"][0] == 0


def test_reconcile_endpoints():
    d = dict.fromkeys(
        (
            "complete",
            "matched",
            "t2",
            "strict",
            "verified",
            "own",
            "full_rule",
            "joint",
        ),
        1,
    )
    d.update(generation_rejected=0, t1_fail=0, own_bad=0, iou_ppm=500000, f1_ppm=800000)
    a = {"cut": 0, "bad": 0, "own": 1}
    assert g.normalize(d, a)["iou"] == 0.5
    for k in ("bad", "own", "cut"):
        with pytest.raises(ValueError):
            g.normalize(d, {**a, k: 1 - a[k]})
    with pytest.raises(ValueError):
        g.normalize({**d, "verified": 0}, a)
