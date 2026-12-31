from tests.test_degree_forest_tables import records


def test_trace_preserves_fixed_map_results():
    scores = {
        r["arm"]: r["geometric"]
        for r in records("draft_role_amounts_scores")
        if r["group"] == "gain"
    }
    rows = records("draft_role_amounts_trace")
    assert len(rows) == len(scores) == 11
    base = rows[0]
    assert base["arm"] == "median"
    for r in rows:
        assert (
            r["n"]
            == 10
            == sum(r[k] for k in ("pass", "only_revised", "only_retained", "both"))
        )
        assert r["pass"] == scores[r["arm"]]
        for k in ("revised", "retained"):
            assert r[k + "_bundles"] == base[k + "_bundles"]
            assert (
                r[k + "_failed"]
                == base[k + "_failed"] + r[k + "_harmed"] - r[k + "_fixed"]
            )
            assert r[k + "_failed"] >= r["both"] + r["only_" + k]
        if r["arm"].startswith("local_"):
            assert r["retained_harmed"] == r["retained_fixed"] == 0
    gain = next(r for r in records("draft_role_amounts_bounds") if r["group"] == "gain")
    assert gain["local_geometric"] == base["pass"] + base["only_revised"]
    assert gain["context_geometric"] == base["n"]
