from tests.test_plan_evidence_tables import read


def test_preserve_both_grades_and_relaxed_height():
    scores = {(r["group"], r["arm"]): r for r in read("panel_tuple_scores")}
    drawn = {
        (r["group"], r["arm"]): r
        for r in read("tuple_drawing_scores")
        if r["policy"] == "predicted"
    }
    old = {r["group"]: r for r in read("height_map_opportunities")}
    rows = {(r["group"], r["arm"]): r for r in read("tuple_reach")}
    assert len(rows) == 15
    for (g, k), z in rows.items():
        assert (
            sum(z["fail_" + m] for m in ("count", "graph", "panels", "edges"))
            + z["complete"]
            == z["n"]
        )
        assert z["graph"] == z["complete"] + z["fail_edges"] + z["fail_panels"]
        assert z["joint"] <= z["executed"] <= z["program"] <= z["roles"] <= z["graph"]
        assert z["ordered_plan_with_program"] <= min(z["oriented"], z["program"])
        assert z["exact"] <= z["oriented"] <= z["incidence"] <= z["graph"]
        if k == "union":
            for m in (
                "graph",
                "incidence",
                "oriented",
                "exact",
                "roles",
                "program",
                "executed",
                "lookup",
                "complete",
                "full_rule",
                "joint",
                "verified",
                "t2",
                "self_pass",
            ):
                counts = [
                    rows[g, a][m] for a in ("height", "repeat", "address", "incident")
                ]
                assert max(counts) <= z[m] <= min(z["n"], sum(counts))
            continue
        for m in ("incidence", "oriented", "exact", "n"):
            assert z[m] == scores[g, k][m]
        for m in ("complete", "full_rule", "self_pass", "verified", "t2", "joint"):
            assert z[m] == drawn[g, k][m]
        if k == "height":
            assert (z["program"], z["lookup"], z["executed"]) == (
                old[g]["height"],
                old[g]["mode"],
                old[g]["height_length"],
            )
    value = rows["novel", "union"]["program"]
    assert read("tuple_reach_gate") == [
        {"program": value, "audit_edits": int(value < 4)}
    ]
