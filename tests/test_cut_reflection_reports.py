from tests.test_plan_evidence_tables import read


def test_crossed_controls():
    results = {(z["arm"], z["method"]): z for z in read("reflection_scores")}
    assert len(results) == 6
    for x in read("reflection_search"):
        arm = x["arm"]
        base = results[arm, "baseline"]
        old = next(
            z
            for z in read("panel_feedback_scores")
            if z["stage"] == "final" and z["model"] == "coupled" and z["arm"] == arm
        )
        source = "autonomous" if arm == "autonomous" else "coupled_declared"
        old["post_complete"] = next(
            z["post_complete"]
            for z in read("novel_realization")
            if z["stage"] == "final" and z["arm"] == source
        )
        assert x["n"] == 42
        assert x["panels"] == (54 if arm == "autonomous" else 50)
        assert x["failed"] == base["t1_fail"] == 25
        assert x["bounded"] <= x["possible"] <= x["panels"]
        assert (
            x["single_designs"]
            <= x["bounded_designs"]
            <= x["possible_designs"]
            <= x["failed"]
        )
        assert x["in_budget"] <= min(x["valid"], x["inside"]) <= x["nontrivial"]
        for k in base.keys() - {
            "arm",
            "method",
            "changed",
            "panels",
            "internal",
            "hull_um",
        }:
            assert (
                base[k] == old[k + "_sum" if k in ("iou_ppm", "f1_ppm", "cd_um") else k]
            )
        for name, method in (("bounded", "chain"), ("single", "single")):
            s = results[arm, method]
            assert s["n"] == 42 and s["t1_fail"] == 25 - x[name + "_designs"]
            assert s["panels"] == x[name] and s["changed"] <= s["panels"]
            assert max(s["peak_um"], s["hull_um"]) <= 10000
            for k in (
                "over",
                "fixed",
                "harmed",
                "self_pass",
                "full_rule",
                "matched",
                "complete",
            ):
                assert s[k] == base[k]
    changes = read("reflection_changes")
    assert len(changes) == 30
    for r in changes:
        a, b = (results[r["arm"], r[k]] for k in ("method", "control"))
        assert r["higher"] + r["lower"] + r["same"] == 42
        assert r["higher"] - r["lower"] == a[r["metric"]] - b[r["metric"]]
        if r["metric"] == "t1_fail":
            assert r["higher"] == 0
