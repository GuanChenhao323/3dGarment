from tests.test_degree_forest_tables import records


def test_conditional_shortlist():
    x = {(r["mode"], r["rank"]): r for r in records("band_count_shortlist")}
    assert len(x) == 8
    z = next(
        r
        for r in records("band_totals_scores")
        if r["method"] == "split" and r["group"] == "missing"
    )
    assert x["through", 4]["pair"] == z["top4"]
    assert x["through", 1]["incidence"] == z["incidence"]
    for i in range(1, 5):
        t = x["through", i]
        assert t["n"] == 26
        assert (
            0
            <= t["exact"]
            <= t["oriented"]
            <= t["incidence"]
            <= t["pair"] - t["failed"]
        )
        for k in (
            "pair",
            "failed",
            "already_tried",
            "incidence",
            "oriented",
            "exact",
            "named",
        ):
            assert sum(x["at", j][k] for j in range(1, i + 1)) == t[k]
