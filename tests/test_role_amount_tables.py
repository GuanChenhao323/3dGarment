"""Check all reported denominators and contrasts without private garments."""

from tests.test_completed_tables import rows

PLANS = {v["support"]: v for v in rows("role_amount_plans")}
RESULTS = {(v["support"], v["method"]): v for v in rows("role_amount_scores")}


def test_denominators_and_membership():
    assert PLANS["all"]["n"] == 388
    for g, r in PLANS.items():
        assert 0 <= r["signed"] <= r["unsigned"] <= r["n"]
        assert len([m for tag, m in RESULTS if tag == g]) == 8
    for (g, m), v in RESULTS.items():
        assert v["n"] == PLANS[g]["n"]
        assert (
            sum(
                v[k]
                for k in (
                    "valid",
                    "generation_rejected",
                    "relation_rejected",
                    "solver_failed",
                )
            )
            == v["n"]
        )
        assert 0 <= v["exact_verified"] <= v["verified"] <= v["complete"] <= v["valid"]
        assert v["over"] == v["raw_over"] - v["fixed"] + v["harmed"]
        if g == "unchanged" and m in ("hybrid", "reverse"):
            original = "learned" if m == "hybrid" else "table"
            assert v == {**RESULTS[g, original], "method": m}
        if g == "all":
            for parts in (
                ("seen", "unseen"),
                ("none", "modal", "other"),
                ("swapped", "unchanged"),
            ):
                for k in (
                    "n",
                    "complete",
                    "matched",
                    "over",
                    "verified",
                    "exact_verified",
                    "generation_rejected",
                    "raw_over",
                ):
                    assert v[k] == sum(RESULTS[tag, m][k] for tag in parts)


def test_exchange_does_not_reassign_repairs():
    for r in rows("role_amount_seams"):
        a = RESULTS[r["support"], r["method"]]
        b = RESULTS[r["support"], r["base"]]
        assert a["matched"] == r["same"] + r["added"]
        assert b["matched"] == r["same"] + r["removed"]
        assert a["over"] == r["introduced"] + r["bad_both"] + r["added_bad"]
        assert b["over"] == r["repaired"] + r["bad_both"] + r["removed_bad"]


def test_donor_recovery_is_conditional():
    counts = rows("role_amount_roles")
    for v in counts:
        assert v["matched"] == sum(
            v[k] for k in ("none", "false_gather", "correct", "wrong_side")
        )
        assert 0 <= v["over"] <= v["common"] <= v["correct"]
        assert 0 <= v["closer"] <= v["amount_changed"] <= v["common"]
        if v["kind"] in ("seam_equal", "ease"):
            assert v["common"] == v["wrong_side"] == v["correct"] == 0
        else:
            assert v["false_gather"] == 0
    for g in PLANS:
        for reader in ("learned", "table"):
            assert (
                sum(
                    v["matched"]
                    for v in counts
                    if v["support"] == g and v["method"] == reader
                )
                == RESULTS[g, "post"]["raw_matched"]
            )


def test_paired_inference_uses_garments():
    moves = {
        (r["support"], r["method"], r["base"], r["metric"]): r
        for r in rows("role_amount_moves")
    }
    for (g, m, b, k), r in moves.items():
        assert r["higher"] + r["lower"] + r["tied"] == r["n"] == PLANS[g]["n"]
        if k in ("verified", "complete", "t1_fail"):
            assert (
                r["higher"] - r["lower"]
                == r["total"]
                == RESULTS[g, m][k] - RESULTS[g, b][k]
            )
    for v in rows("role_amount_intervals"):
        r = moves[v["support"], v["method"], v["control"], v["metric"]]
        assert all(v[k] == r[k] for k in ("higher", "lower", "tied", "n"))
        scale = 1 if v["metric"].endswith("_ppm") else 1000000
        assert abs(v["ppm"] - r["total"] * scale / r["n"]) <= 0.501
        assert v["lo_ppm"] <= v["hi_ppm"] and 0 <= v["p_ppm"] <= 1000000


def test_t2_spr_and_verification_are_separate():
    records = rows("role_amount_stages")
    stages = {(r["support"], r["stage"], r["method"]): r for r in records}
    assert len(stages) == len(records) == 15 * len(PLANS)
    for (g, stage, m), r in stages.items():
        assert 0 <= r["verified"] <= r["spr"] <= r["t2"] <= r["valid"] <= r["n"]
        assert r["verified"] <= r["complete"]
        if stage == "after":
            v = RESULTS[g, m]
            for k in (
                "t2",
                "verified",
                "over",
                "matched",
                "complete",
                "valid",
                "iou_ppm",
                "f1_ppm",
                "t1_fail",
            ):
                assert v[k] == r[k]
    for r in rows("role_amount_stage_moves"):
        a = stages[r["support"], "after", r["method"]]
        b = stages[r["support"], r["base_stage"], r["base"]]
        assert r["gain"] + r["loss"] + r["tie"] == r["n"]
        assert r["gain"] - r["loss"] == a[r["metric"]] - b[r["metric"]]
