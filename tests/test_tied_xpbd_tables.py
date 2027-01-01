from tests.test_degree_forest_tables import records


def test_all_scheduled_runs_and_consistent_paired_summaries():
    rows = records("tied_answer_xpbd")
    cols = {(r["contrast"], r["metric"]): r for r in rows}
    assert len(cols) == len(rows) == 18
    for (scope, key), r in cols.items():
        assert r["scheduled"] == {"standard": 4, "refinement": 1}[scope]
        assert r["lower"] + r["higher"] + r["tied"] == r["paired"]
        for k in ("baseline_complete", "variant_complete"):
            assert r["paired"] <= r[k] <= r["scheduled"]
        if key == "fall":
            assert r["after_sum"] - r["before_sum"] == r["higher"] - r["lower"]
        if r["paired"] == 1:
            assert r["twice_median_difference"] == 2 * (
                r["after_sum"] - r["before_sum"]
            )
        if not r["paired"]:
            assert r["twice_median_difference"] == "NA"
