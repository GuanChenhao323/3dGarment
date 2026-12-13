"""A continuation must be accountable to the original target and geometry."""

import json

from continue_generated_geometry import CAP, prefix, sha
from grade_generated_geometry import one, summarize

from sewable.gen.stitch_program import compact, targets
from tests.test_stitch_program import record


def setup():
    ref = record()
    g = json.loads(ref["geometry_text"])
    for panel in g["panels"]:
        panel["place"] = [0] * 6
    ref["geometry_text"] = compact(g)
    docs = targets(ref)
    a, b = docs["geometry"], docs["program"]
    t = prefix(a)
    assert b.startswith(t)
    return (
        ref,
        a,
        b,
        {
            "source": sha(a),
            "prefix": sha(t),
            "prefix_tokens": 222,
            "status": "complete",
            "suffix": b[len(t) :],
            "diagnostics": {
                "complete": True,
                "phase": "done",
                "dead_end": False,
                "tokens": 33,
            },
        },
    )


def test_correct_or_invented_continuation():
    ref, a, b, v = setup()
    good = one(1, ref, a, b, v)
    assert good["geometry"]["stage"] == "complete"
    assert good["continued"]["scores"] == good["program"]["scores"]
    pred = good["continued"]["scores"]["predicted"]
    assert pred["t2"] == pred["gather_correct"] == pred["ease_correct"] == 1
    assert pred["correct"] == pred["matched"] == 3
    wrong = one(1, ref, a, b, dict(v, suffix='":[0,0,0]}'))
    bad = wrong["continued"]["scores"]["predicted"]
    assert bad["t2"] == bad["gather_correct"] == bad["ease_correct"] == 0
    assert bad["correct"] == 1
    assert bad == good["geometry"]["scores"]["equal"]


def test_no_recovery_on_invalid_generation_or_truncation():
    ref, a, b, v = setup()
    missing = one(1, ref, "", "", {"source": sha(""), "status": "generation_rejected"})
    expired = one(
        2,
        ref,
        a,
        b,
        {
            "prefix": v["prefix"],
            "source": sha(a),
            "prefix_tokens": CAP,
            "status": "prefix_limit",
        },
    )
    table = summarize([{"unseen": False, "arms": r} for r in (missing, expired)])
    z = next(r for r in table["scores"] if r["method"] == "continued_predicted")
    assert z["n"] == 2 and z["n_gt"] == 6
    assert z["relation_rejected"] == z["generation_rejected"] == 1
    assert (
        z["verified"] == z["t2"] == z["correct"] == z["cd_n"] == 0 and z["cd_um"] == ""
    )
    assert z["target_gather"] == z["target_ease"] == z["target_other"] == 2


def test_contrasts_match_all_rows():
    ref, a, b, v = setup()
    z = one(1, ref, a, b, v)
    row = {"unseen": True, "arms": z}
    full = summarize([row] * 500)
    assert len(full["scores"]) == 16
    for r in full["contrasts"]:
        assert r["n"] == 500 and r["higher"] + r["lower"] + r["tied"] == 500
    assert any(
        r["method"] == "continued_predicted"
        and r["control"] == "geometry_equal"
        and r["metric"] == "t2"
        and r["higher"] == 500
        for r in full["contrasts"]
    )


def test_match_requirement_separate_from_checker():
    from count_generated_spr import indicators

    ref, a, b, v = setup()
    arm = one(1, ref, a, b, v)["continued"]
    official = next(r for r in arm["rows"] if r["method"] == "predicted")
    item = arm["trace"]["arms"]["predicted"]
    assert official["t2"] == 1
    unmatched = dict(official, status="no_match", matched=0, t2=0, complete=0)
    out = indicators(unmatched, item, {"verified": 0})
    assert out["checker_t2"] == out["unmatched_t2"] == out["no_match"] == 1
    assert out["paired_t2"] == out["paired_spr"] == 0
