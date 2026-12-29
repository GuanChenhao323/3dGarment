from tests.test_plan_evidence_tables import read


def test_generated_layout_coverage_and_independent_scores():
    table = {
        (r["policy"], r["model"], r["stage"], r["arm"]): r
        for r in read("tuple_allocation")
    }
    signed = {
        r["arm"]: r["signed"] for r in read("tuple_signed") if r["group"] == "novel"
    }
    prior = {
        r["arm"]: r
        for r in read("tuple_drawing_scores")
        if r["group"] == "novel" and r["policy"] == "predicted"
    }
    assert len(table) == 60
    for (policy, m, s, a), r in table.items():
        assert r["n"] == 42 == r["eligible"] + r["missing"]
        assert r["eligible"] == (signed[a] if policy == "transfer" else 42)
        assert r["joint"] <= min(r["verified"], r["clean_complete"], r["full_rule"])
        assert r["clean_complete"] <= min(r["complete"], r["clean"])
        assert r["clean"] <= r["self_pass"] <= r["valid"] <= r["eligible"]
        if a == "union":
            for metric in ("joint", "self_pass", "clean", "verified", "complete", "t2"):
                vals = [table[policy, m, s, k][metric] for k in prior]
                assert max(vals) <= r[metric] <= sum(vals)
            continue
        assert (
            sum(
                r[k]
                for k in (
                    "valid",
                    "solver_failed",
                    "relation_rejected",
                    "generation_rejected",
                )
            )
            == r["eligible"]
        )
        if policy == "own" and m == "free_image" and s == "final":
            for key in (
                "complete",
                "t1_fail",
                "joint",
                "verified",
                "full_rule",
                "self_pass",
                "t2",
            ):
                assert r[key] == prior[a][key]
            assert (
                r["iou_ppm"] == prior[a]["iou_sum"]
                and r["f1_ppm"] == prior[a]["f1_sum"]
            )
    gates = read("tuple_allocation_gate")
    assert len(gates) == 8
    for z in gates:
        f = table["own", "free_image", "final", z["arm"]]
        b = table["own", z["model"], "final", z["arm"]]
        assert z["gain"] == b["joint"] - f["joint"]
        assert z["benefit"] == int(
            z["gain"] > 0
            and b["t1_fail"] <= f["t1_fail"]
            and all(b[k] >= f[k] for k in ("iou_ppm", "f1_ppm", "t2"))
        )
    f = table["transfer", "free_image", "final", "union"]
    c = table["transfer", "coupled_image", "final", "union"]
    delta = {k: c[k] - f[k] for k in ("self_pass", "clean", "complete", "joint")}
    assert read("tuple_transfer_gate") == [
        {**delta, "address_loss": int(delta["self_pass"] >= 3 and delta["joint"] < 2)}
    ]
