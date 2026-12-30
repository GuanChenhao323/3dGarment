from tests.test_degree_forest_tables import records


def test_changed_multipliers():
    rows = records("neighbor_applicability")
    assert len(rows) == 6
    data = {
        (x["policy"], x["method"]): x
        for x in records("neighbor_readout")
        if x["group"] == "all"
    }
    for r in rows:
        key = r["policy"], r["method"]
        v = data[key]
        assert r["valid"] == v["n"] - v["generation_rejected"]
        assert r["changes"] == v["address_changes"] and r["changed"] == v["changed"]
        assert r["changes"] == sum(
            r[k]
            for k in (
                "unmatched",
                "type",
                "donor",
                "both_pass",
                "both_fail",
                "gain",
                "loss",
            )
        )
        assert r["gain"] == r["loss"] == 0
        assert (
            v["complete"] - v["full_rule"]
            >= r["eligible"]
            >= r["any_wrong"]
            >= r["all_wrong"]
            >= 0
        )
        assert r["any_wrong"] <= r["complete"] <= r["changed"]
