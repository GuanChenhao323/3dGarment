from tests.test_degree_forest_tables import records


def test_relative_feasibility():
    scores = records("gather_relative_scores")
    origins = records("gather_relative_origins")
    assert (len(scores), len(origins)) == (15, 30)
    for g, n, b in (("directed", 152, 97), ("errors", 55, 0), ("gains", 10, 1)):
        t = {r["scope"]: r for r in scores if r["group"] == g}
        a, p, c, w = (t[k] for k in ("independent", "pair", "component", "garment"))
        assert a["variables"] >= p["variables"] >= c["variables"] >= w["variables"]
        assert a["scale"] == a["absolute"] == a["add"]
        for r in t.values():
            assert r["n"] == n and r["median"] == b
            assert r["multiple"] <= r["active"] <= r["variables"]
            assert r["needed"] + r["empty"] >= r["active"] + r["multiple"]
            assert max(r["ease"], r["fixed"]) <= r["outside"] <= r["ease"] + r["fixed"]
            for k in ("absolute", "scale", "add"):
                assert b <= r[k] <= n - r["outside"] and r[k] <= a[k]
        for k in ("absolute", "scale", "add"):
            assert p[k] >= c[k] >= w[k]
        for r in origins:
            if r["group"] != g:
                continue
            assert r["miss"] <= r["n"]
            assert r["miss"] == sum(
                r[x] for x in ("direct", "factor", "unnamed", "multiple", "other")
            )
            assert r["outside"] == r["miss"] - r["direct"] - r["factor"]
        if g == "gains":
            m = next(
                r for r in records("draft_role_amounts_trace") if r["arm"] == "median"
            )
            for area in ("revised", "retained"):
                assert (
                    sum(
                        r["miss"]
                        for r in origins
                        if r["group"] == g and r["area"] == area
                    )
                    == m[area + "_median_gather"]
                )
    (gate,) = records("gather_relative_gate")
    t = {r["scope"]: r for r in scores if r["group"] == "directed"}
    a, p, c = (t[k] for k in ("independent", "pair", "component"))
    assert gate["advance"] == int(
        10 * (c["scale"] - 97) >= 9 * (a["scale"] - 97)
        and c["scale"] > c["absolute"]
        and 5 * c["variables"] <= 4 * p["variables"]
    )
