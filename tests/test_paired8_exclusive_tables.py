from tests.test_degree_forest_tables import records


def test_exclusive_totals():
    totals = records("paired8_exclusive_scores")
    look = {r["method"]: r for r in records("paired8_lookup_scores")}
    direction = {r["method"]: r for r in records("paired8_direction")}
    assert len(totals) == 126
    table = {(r["metric"], r["event"], r["arm"]): r for r in totals}
    for k in direction:
        r = table["all", "all", k]
        for m in ("complete", "verified"):
            assert r[m] == direction[k][m]
        if k in look:
            for m in ("t2", "strict", "verified", "joint", "full_rule", "own"):
                assert r[m] == look[k][m]
            for m in ("iou_ppm", "f1_ppm"):
                assert abs(r[m] / r["n"] - look[k][m]) <= 0.5001
        for endpoint in ("joint", "verified", "complete"):
            sub = [z for z in totals if z["metric"] == endpoint and z["arm"] == k]
            for m in ("n", "complete", "t2", "verified", "strict", "iou_ppm", "f1_ppm"):
                assert sum(x[m] for x in sub) == r[m]
    for r in records("paired8_generation_scores"):
        if r["support"] == "all" and r["method"].endswith("_declared"):
            q = table["all", "all", r["method"]]
            for m in ("n", "complete", "t2", "verified"):
                assert r[m] == q[m]


def test_exclusive_partition():
    cases = records("paired8_exclusive_cases")
    paths = records("paired8_exclusive_paths")
    assert len(cases) == 32 and len(paths) == 24
    (decision,) = records("paired8_exclusive_decision")
    for metric in ("joint", "verified"):
        for winner, arm, other in (
            ("program", "program_emitted", "geometry_procedure"),
            ("geometry", "geometry_procedure", "program_emitted"),
        ):
            sub = [r for r in cases if (r["metric"], r["winner"]) == (metric, winner)]
            bits = [
                r for r in paths if r["metric"] == metric and r[arm] and not r[other]
            ]
            assert sum(r["n"] for r in sub) == sum(r["n"] for r in bits)
            assert sum(r["preserve"] for r in sub) == sum(
                r[winner + "_preserves"] for r in bits
            )
            assert sum(r["program_procedure"] for r in sub) == sum(
                r["n"] * r["program_procedure"] for r in bits
            )
    assert (
        decision["exclusive"]
        == 30
        == sum(decision[m] for m in ("missing", "recovered", "still_failed"))
    )
    assert decision["missing"] == sum(
        r["n"]
        for r in cases
        if r["metric"] == "verified"
        and r["loser_stage"] in ("structure", "mapping", "rejected")
    )
