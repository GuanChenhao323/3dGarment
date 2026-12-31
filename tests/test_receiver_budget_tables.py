from tests.test_degree_forest_tables import records


def test_scores_and_budgets():
    s = {(r["group"], r["arm"]): r for r in records("receiver_budget_scores")}
    c = {r["group"]: r for r in records("receiver_budget_capacity")}
    assert len(s) == 16 and len(c) == 5
    for x in records("rank_observed_scores"):
        g = x["group"]
        assert c[g]["median"] == x["median"] and c[g]["far"] == x["compact"]
        assert c[g]["observed"] == x["observed"] and c[g]["n"] == x["n"]
        for k in ("far", "fixed", "receiver"):
            assert c[g]["median"] <= c[g][k] <= c[g]["observed"]
        if g == "short":
            continue
        for a in ("median", "far", "fixed", "receiver"):
            r = s[g, a]
            assert r["n"] == x["n"] and 0 <= r["changed"] <= x["n"]
            assert 0 <= r["exact"] <= r["signed"] <= x["n"]
            assert r["exact"] <= c[g][a]
    for x in records("rank_command_scores"):
        if x["group"] != "short" and x["arm"] in ("signed", "exact"):
            assert s[x["group"], "median"][x["arm"]] == x["full"]
    for r in records("receiver_budget_pairs"):
        g, k, m = r["group"], r["control"], r["metric"]
        diff = (
            c[g]["receiver"] - c[g][k]
            if m == "capacity"
            else s[g, "receiver"][m] - s[g, k][m]
        )
        assert diff == r["gain"] - r["loss"]
    ci = records("receiver_budget_intervals")
    assert len(ci) == 12 and all(
        r["delta_ppm"] == 2000 * (r["gain"] - r["loss"]) and r["groups"] == 325
        for r in ci
    )
    for r in records("receiver_budget_training"):
        assert r["entries"] == (13933 if r["group"] == "all" else 6105)
        assert r["chosen"] <= r["menu"] <= r["occurrences"]
        if r["arm"] != "fixed":
            assert r["median"] <= r["chosen"]
    z = s["all", "receiver"]
    draw = (
        z["signed"] >= 124
        and z["signed"] > max(s["all", a]["signed"] for a in ("far", "fixed"))
        and z["exact"] >= 78
    )
    assert records("receiver_budget_gate") == [
        {"select": int(c["all"]["receiver"] >= 255), "draw": int(draw)}
    ]
