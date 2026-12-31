from tests.test_degree_forest_tables import records


def test_partition_recheck():
    keys = ("group", "arm", "range")

    def indexed(name):
        rows = records(name)
        by_key = {tuple(r[m] for m in keys): r for r in rows}
        assert len(rows) == len(by_key) == 36
        return by_key

    old = indexed("panel_quotient")
    new = indexed("panel_partitions")
    assert new.keys() == old.keys()
    for k, r in new.items():
        o = old[k]
        for m in ("n", "eligible", "components", "loops", "seams", "attach"):
            assert o[m] == r[m]
        assert r["verified_positive"] == o["yes"]
        assert r["prior_unknown"] == o["unresolved"]
        assert 0 <= r["unresolved"] + r["new_positive"] <= r["prior_unknown"]
        assert r["yes"] == o["yes"] + r["new_positive"]
        assert (
            r["search"]
            == o["search"] + r["prior_unknown"] - r["unresolved"] - r["new_positive"]
        )
        assert o["overlap"] <= r["overlap"] <= min(r["attach"], r["yes"])
        assert r["union"] == r["attach"] + r["yes"] - r["overlap"]
        assert o["union"] <= r["union"] <= r["upper"] <= o["upper"]
        assert r["max_states"] <= 500000
    assert records("panel_partitions_gate") == records("panel_quotient_gate")
