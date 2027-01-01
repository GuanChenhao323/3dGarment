from tests.test_degree_forest_tables import records


def test_observed_recall_and_shift():
    scores = records("incident_shortlist_scores")
    pairs = records("incident_shortlist_pairs")
    support = {
        (r["arm"], "new" if r["new"] else r["group"]): r
        for r in records("incident_witness_scores")
        if not r["new"] or r["group"] == "all"
    }
    table = {(r["arm"], r["group"], r["source"]): r for r in scores}
    assert len(table) == len(scores) == 32
    for (arm, g, src), r in table.items():
        assert (
            0
            <= r["k1"]
            <= r["k8"]
            <= r["k32"]
            <= r["directed"]
            == support[arm, g]["shared"]
            <= r["n"]
        )
        if g == "novel":
            for k in ("k1", "k8", "k32"):
                assert r[k] <= table[arm, "unseen", src][k] <= table[arm, "all", src][k]
    assert len(pairs) == 12
    for p in pairs:
        a = p["arm"]
        src = p["source"]
        k = "k" + str(p["budget"])
        m = table[a, "all", src][k] - table[a, "all", src + "_shift"][k]
        assert m == p["gain"] - p["loss"]
        assert p["groups"] == 325 and p["delta_ppm"] == m * 2000
        assert p["screen"] == int(k == "k8" and m >= 5 and p["lo_ppm"] > 0)
