from tests.test_degree_forest_tables import records


def test_native_edits_against_earlier_archive():
    rows = records("query_gather_response")
    index = {(r["endpoint"], r["scope"], r["method"]): r for r in rows}
    assert len(index) == len(rows) == 12
    source = records("gather_interventions_111")
    for (key, scope, k), r in index.items():
        if scope == "all":
            field = "response" if key == "ratio" else "material"
            assert r["responses"] == sum(z[field] for z in source)
            assert r["edits"] == sum(z["edits"] for z in source)
        assert r["designs"] == 111 and r["gathers"] == 975
        assert r["responses"] >= r["responding"] >= r["active"] >= r["exact"]
        assert r["responding_designs"] >= r["active_designs"] >= r["exact_designs"]
        assert r["true_peers"] == r["recovered"] + r["omitted"]
        assert (
            r["recovered"]
            <= r["covered_by_all"]
            == index[key, scope, "all"]["recovered"]
        )
        assert r["missed"] + r["spurious"] >= r["active"] - r["exact"]
        assert r["active"] == index[key, "multi", k]["active"]
        assert r["edit_gate"] == 0


def test_edit_scope_does_not_depend_on_method():
    rows = records("query_gather_response")
    for mode in ("ratio", "physical"):
        for s in ("all", "multi"):
            g = [r for r in rows if r["endpoint"] == mode and r["scope"] == s]
            for field in (
                "active",
                "active_designs",
                "true_peers",
                "responses",
                "edits",
            ):
                assert len({r[field] for r in g}) == 1
            a, b, c = g
            assert (a["method"], b["method"], c["method"]) == ("single", "tied", "all")
            assert a["recovered"] == a["extra"] == 0
            assert b["extra"] <= c["extra"] and b["omitted"] >= c["omitted"]
