from tests.test_plan_evidence_tables import read


def test_post_projection_conservation_and_prior_reproduction():
    prior = {
        (r["group"], r["policy"]): r
        for r in read("height_drawing_scores")
        if r["arm"] == "height"
    }
    t = {(r["group"], r["method"]): r for r in read("ratio_outcomes")}
    assert len(t) == 24
    for (g, k), r in t.items():
        raw = prior[g, "raw"]
        assert (
            r["n"]
            == raw["n"]
            == sum(
                r[m]
                for m in (
                    "valid",
                    "generation_rejected",
                    "solver_failed",
                    "relation_rejected",
                )
            )
        )
        assert r["peak_um"] <= 10000
        assert 0 <= r["joint"] <= min(r["verified"], r["self_pass"], r["full_rule"])
        assert r["verified"] <= min(r["t2"], r["complete"], r["stable_cut"])
        if r["valid"] == r["n"]:
            assert r["matched"] == raw["matched"] and r["complete"] == raw["complete"]
            assert r["over"] == raw["over"] - r["fixed"] + r["harmed"]
        if (g, k) in prior:
            assert all(r[m] == prior[g, k][m] for m in r if m != "method")
        for x in ("iou", "f1"):
            assert r[x + "_ppm"] == round(r[x + "_sum"] / r["n"])
    contrasts = read("ratio_outcome_pairs")
    assert len(contrasts) == 294
    for z in contrasts:
        g, k, m = z["group"], z["control"], z["metric"]
        a, b = t[g, "physical"], t[g, k]
        if m in (
            "joint",
            "verified",
            "t2",
            "t1_fail",
            "complete",
            "strict",
            "full_rule",
            "self_pass",
        ):
            assert a[m] - b[m] == z["higher"] - z["lower"]
        if m.endswith("_ppm"):
            key = m.replace("_ppm", "_sum")
            assert abs(z["delta"] - (a[key] - b[key]) / a["n"]) <= 0.50001
        else:
            assert z["delta"] == round(1e6 * (a[m] - b[m]) / a["n"])
    (test,) = [
        z
        for z in contrasts
        if (z["group"], z["control"], z["metric"]) == ("all", "classic", "joint")
    ]
    a, b = t["all", "physical"], t["all", "classic"]
    flags = {
        "joint": int(test["lo"] > 0),
        "verified": int(a["verified"] >= b["verified"]),
        "cuts": int(a["t1_fail"] <= b["t1_fail"]),
        "fidelity": int(
            min(a[k] - b[k] for k in ("iou_sum", "f1_sum")) >= -2000 * a["n"]
        ),
    }
    assert read("ratio_outcome_gate") == [
        {**flags, "advance": int(all(flags.values()))}
    ]


def test_signed_to_joint_transitions_are_paired():
    table = read("ratio_transfer")
    signed = {
        r["reader"]: r
        for r in read("ratio_signed_scores")
        if r["group"] == "all" and r["arm"] == "height"
    }
    geom = {r["method"]: r for r in read("ratio_outcomes") if r["group"] == "all"}
    assert len(table) == 12
    for k in ("classic", "shared", "snapped"):
        vals = {r["signed"]: r for r in table if r["control"] == k}
        assert sum(z["n"] for z in vals.values()) == 500
        assert sum(z["off_grid"] for z in vals.values()) == 38
        assert vals["gain"]["n"] + vals["both"]["n"] == signed["physical"]["full"]
        assert vals["loss"]["n"] + vals["both"]["n"] == signed[k]["full"]
        assert (
            vals["gain"]["off_grid"] + vals["both"]["off_grid"]
            == signed["physical"]["new_grid"]
        )
        for z in vals.values():
            assert (
                sum(z["joint_" + j] for j in ("gain", "loss", "both", "neither"))
                == z["n"]
            )
            assert z["joint_gain"] + z["joint_both"] == z["physical_joint"]
            assert z["joint_loss"] + z["joint_both"] == z["control_joint"]
        for name, arm in (("physical", "physical"), ("control", k)):
            for m in ("complete", "full_rule", "self_pass", "t2", "verified", "joint"):
                assert sum(r[name + "_" + m] for r in vals.values()) == geom[arm][m]
        for z in read("ratio_outcome_pairs"):
            if (z["group"], z["control"], z["metric"]) == ("all", k, "joint"):
                assert sum(r["joint_gain"] for r in vals.values()) == z["higher"]
                assert sum(r["joint_loss"] for r in vals.values()) == z["lower"]
