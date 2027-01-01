from tests.test_degree_forest_tables import records


def test_direct_readers_on_both_generators():
    table = {
        (r["group"], r["arm"], r["method"]): r for r in records("incident_free_scores")
    }
    assert len(table) == 27
    for r in records("rooted_scores"):
        if r["mode"] in ("named", "root") and r["kind_group"] == "all":
            s = table[r["cohort"], r["arm"], r["mode"]]
            assert all(r[k] == s[k] for k in r.keys() & s.keys())
    for (g, a, m), r in table.items():
        b = table[g, a, "named"]
        for k in ("n", "target", "match", "complete", "rejected", "no_match"):
            assert r[k] == b[k]
        assert r["three"] == r["seam_equal"] + r["ease"] + r["gather"]
        assert r["three"] <= r["side"] <= r["kind"] <= r["match"] <= r["target"]
        assert (
            r["full_rule"]
            <= r["full_side"]
            <= r["complete"]
            <= r["n"] - r["rejected"] - r["no_match"]
        )
    for z in records("incident_free_pairs"):
        x, y = (table[z["group"], z["arm"], z[k]] for k in ("method", "control"))
        d = x[z["metric"]] - y[z["metric"]]
        if z["metric"].startswith("full"):
            assert z["up"] - z["down"] == d
        assert round(d * 1e6 / x["n"]) == z["delta_ppm"]
    for r in records("incident_free_gate"):
        a = r["arm"]
        x, b, y = (table["all", a, m] for m in ("pair", "named", "root"))
        assert r["margin"] == x["full_rule"] - {"geometry": 63, "program": 58}[a]
        assert r["full"] == x["full_rule"] - b["full_rule"]
        assert r["side"] == x["side"] - y["side"]
        assert r["expand"] == int(r["margin"] > 0 and min(r["full"], r["side"]) >= 0)
