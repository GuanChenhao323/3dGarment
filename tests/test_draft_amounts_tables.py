from tests.test_degree_forest_tables import records


def test_scope_predictions_and_bounds():
    scores = {(r["group"], r["arm"]): r for r in records("draft_role_amounts_scores")}
    bounds = {r["group"]: r for r in records("draft_role_amounts_bounds")}
    assert len(scores) == 66 and len(bounds) == 6
    for (g, k), r in scores.items():
        b = bounds[g]
        assert r["n"] == b["n"] and r["exact"] <= r["signed"] <= r["n"]
        scope = "local" if k == "median" else k.split("_")[0]
        assert r["changed"] <= b["eligible" if scope == "local" else "relabeled"]
        for m in ("signed", "exact", "geometric"):
            assert r[m] <= b[scope + "_" + m] <= b["context_" + m] <= b["n"]
            assert scores[g, "median"][m] <= b["local_" + m]
        assert b["context_geometric"] <= b["directed"] <= b["complete"]
    for r in records("draft_projection_transitions"):
        if r["arm"] == "fused_graph" and r["status"] == "gain" and r["group"] == "all":
            b = bounds["gain"]
            assert b["n"] == b["relabeled"] == r["n"]
            assert b["context_signed"] == r["signed"]
            assert b["context_exact"] == r["exact"]
            assert scores["gain", "median"]["geometric"] == r["full_rule"]
    for r in records("draft_roles_scores"):
        if r["arm"] == "fused_graph":
            d = scores[r["group"], "median"]
            assert d["signed"] == r["program"] and d["exact"] == r["exact_program"]
            assert bounds[r["group"]]["relabeled"] == r["changed"]
    for r in records("draft_projection_scores"):
        if r["arm"] == "fused_graph":
            assert scores[r["group"], "median"]["geometric"] == r["full_rule"]
            for m in ("joint", "t2", "verified", "complete"):
                assert r[m] == bounds[r["group"]][m]


def test_draft_amount_gate():
    t = {(r["group"], r["arm"]): r for r in records("draft_role_amounts_scores")}
    for r in records("draft_role_amounts_pairs"):
        g, k, c, m = r["group"], r["arm"], r["control"], r["metric"]
        diff = t[g, k][m] - t[g, c][m]
        assert diff == r["gain"] - r["loss"]
        if g == "all":
            assert r["groups"] == 325 and r["delta_ppm"] == diff * 2000
    (gate,) = records("draft_role_amounts_gate")
    a, b = t["all", "context_graph"], t["all", "median"]
    assert gate["signed"] == int(a["signed"] >= b["signed"] + 5)
    assert gate["controls"] == int(
        all(
            a["signed"] > t["all", "context_" + k]["signed"]
            for k in ("pair", "proxy", "ratio", "separate")
        )
    )
    assert gate["exact"] == int(a["exact"] >= b["exact"])
    assert gate["geometric"] == int(a["geometric"] > b["geometric"])
    assert gate["advance"] == int(all(v for k, v in gate.items() if k != "advance"))
