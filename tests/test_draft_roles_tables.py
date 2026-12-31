from tests.test_degree_forest_tables import records


def test_draft_graph_results():
    rows = records("draft_roles_scores")
    t = {(r["group"], r["arm"]): r for r in rows}
    assert len(t) == 32
    for r in rows:
        assert (
            r["n"]
            == {"all": 500, "unseen": 111, "novel": 42, "novel_signed": 6}[r["group"]]
        )
        assert r["program"] <= r["donor"] <= r["type"] <= r["signed"]
        assert r["exact_program"] <= r["exact_donor"] <= r["exact_type"] <= r["exact"]
        assert r["role_changed"] <= r["changed"] <= r["n"]
        assert r["type"] + r["different_counts"] + r["wrong_locations"] == r["signed"]
        for m in ("program", "donor", "type"):
            assert r["exact_" + m] <= r[m]
    for r in records("rank_command_scores"):
        if r["group"] != "short" and r["arm"] in ("signed", "exact"):
            v = t[r["group"], "height"]
            p = "" if r["arm"] == "signed" else "exact_"
            assert (r["kind"], r["donor"], r["full"]) == (
                v[p + "type"],
                v[p + "donor"],
                v[p + "program"],
            )
    for r in records("draft_roles_pairs"):
        g, m = r["group"], r["metric"]
        assert t[g, r["method"]][m] - t[g, r["control"]][m] == r["gain"] - r["loss"]
    ci = records("draft_roles_intervals")
    assert len(ci) == 48 and all(
        r["groups"] == 325 and r["delta_ppm"] == 2000 * (r["gain"] - r["loss"])
        for r in ci
    )
    (gate,) = records("draft_roles_gate")
    for k, p in (("fused", "fused_"), ("standalone", "")):
        z = t["all", p + "graph"]
        assert gate[k] == int(
            z["donor"] >= 206
            and z["program"] >= 119
            and z["donor"] > max(t["all", p + m]["donor"] for m in ("proxy", "pair"))
        )
