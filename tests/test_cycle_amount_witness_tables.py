from tests.test_degree_forest_tables import records


def test_amount_witnesses():
    scores = {
        (r["group"], r["arm"]): r
        for r in records("panel_cycles_scores")
        if r["version"] == "physical"
    }
    rows = records("cycle_amount_support")
    tab = {(r["group"], r["arm"]): r for r in rows}
    assert len(rows) == len(tab) == 25
    for key, r in tab.items():
        assert (
            0
            <= r["full"]
            <= r["one"]
            <= r["local"]
            <= r["shared"]
            <= r["relaxed"]
            <= r["directed"]
            <= r["signed"]
            <= r["n"]
        )
        assert r["single_error"] + r["multiple_errors"] == r["directed"] - r["full"]
        if key in scores:
            for k in ("n", "directed", "full"):
                assert scores[key][k] == r[k]
            assert scores[key]["oriented"] == r["signed"]
    for group, original in [("new", "all"), ("new_unseen", "unseen")]:
        old = [
            v
            for v in records("panel_cycles_pairs")
            if v["version"] == "physical"
            and v["group"] == original
            and v["arm"] == "counts"
            and v["control"] == "shape"
            and v["metric"] == "directed"
        ]
        assert (
            old[0]["gain"]
            == tab[group, "counts"]["directed"]
            == tab[group, "counts"]["n"]
        )
        assert tab[group, "shape"]["directed"] == 0
