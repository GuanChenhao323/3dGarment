from tests.test_plan_evidence_tables import SIZES, read


def test_common_projection():
    prior = {(r["support"], r["method"]): r for r in read("joint_ease_scores")}
    original = {
        r["support"]: r for r in read("bounded_centers_scores") if r["method"] == "free"
    }
    scores = {(r["support"], r["method"]): r for r in read("execute_ease_scores")}
    assert len(scores) == 30
    for (tag, k), s in scores.items():
        old = original[tag]
        before = prior[tag, "interval" if k == "attached" else k]
        assert (
            s["n"]
            == SIZES[tag]
            == sum(
                s[t]
                for t in (
                    "valid",
                    "generation_rejected",
                    "relation_rejected",
                    "solver_failed",
                )
            )
        )
        assert s["full_rule"] == before["full_rule"]
        assert (
            s["exact_joint"]
            <= s["joint"]
            <= min(s["self_pass"], s["full_rule"], s["verified"])
        )
        assert s["verified"] <= s["strict"] <= s["complete"] <= s["valid"]
        assert (
            s["over"] + s["fixed"] - s["harmed"]
            == old["over"] + old["fixed"] - old["harmed"]
        )
        if k in ("separate", "attached"):
            assert not s["solution_changed"]
            for f in (
                "iou_ppm",
                "f1_ppm",
                "t1_fail",
                "over",
                "t2",
                "verified",
                "fixed",
                "harmed",
            ):
                assert s[f] == old[f]
            assert s["joint"] == before["joint"]
    pairs = read("execute_ease_pairs")
    assert len(pairs) == 300
    for r in pairs:
        t = r["support"]
        a, b = [scores[t, r[k]][r["metric"]] for k in ("method", "control")]
        assert r["n"] == SIZES[t] == r["higher"] + r["lower"] + r["same"]
        if r["metric"].endswith("_ppm"):
            assert abs(r["delta_ppm"] - (a - b)) <= 1
        else:
            assert r["delta_ppm"] == round(1e6 * (a - b) / r["n"])
        if r["metric"] in (
            "joint",
            "verified",
            "t2",
            "strict",
            "self_pass",
            "exact_joint",
            "t1_fail",
        ):
            assert a - b == r["higher"] - r["lower"]
