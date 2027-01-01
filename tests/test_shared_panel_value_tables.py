from tests.test_degree_forest_tables import records


def test_raw_counts_and_selection():
    v = records("shared_value_scores")
    z = {(r["group"], r["source"], r["method"]): r for r in v}
    assert len(z) == len(v) == 48
    for (g, s, _), r in z.items():
        a, b = z[g, s, "original"], z[g, s, "ceiling"]
        for key in ("match", "complete", "full_side", "equal", "rejected", "no_match"):
            assert r[key] == a[key]
        for key in ("three", "full_rule", "ease", "gather"):
            assert r[key] <= b[key]
        assert r["full_rule"] <= r["full_side"] <= r["complete"]
        assert r["three"] == r["equal"] + r["ease"] + r["gather"] <= r["match"]
    for r in records("proposal_intact"):
        if r["metric"] == "full_rule" and r["family"] == "learned":
            for k, source in (("spatial", "height"), ("auto", "program")):
                assert r[k] == z[r["group"], source, "original"]["full_rule"]
    for s, expected in (("height", (10096, 8586)), ("program", (7632, 6557))):
        r = z["all", s, "original"]
        assert (r["match"], r["three"]) == expected
    p = records("shared_value_pairs")
    assert len(p) == 192
    for r in p:
        a, b = [z[r["group"], r["source"], r[k]] for k in ("method", "control")]
        diff = a[r["metric"]] - b[r["metric"]]
        assert round(1e6 * diff / r["n"]) == r["delta_ppm"]
        if r["metric"] == "full_rule":
            assert diff == r["gains"] - r["losses"]
            if r["method"] == "ceiling":
                assert r["losses"] == 0
