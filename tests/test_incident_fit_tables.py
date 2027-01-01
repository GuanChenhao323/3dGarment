from tests.test_degree_forest_tables import records


def test_preferred_reader_requires_both_endpoints():
    a, b = records("incident_fit_scores")
    assert (a["arm"], b["arm"]) == ("pair", "incident")
    for r in (a, b):
        assert r["n"] == 1663 and r["groups"] == 388
        assert r["size"] + 245560 == 301662
        assert r["passes"] <= r["correct"] <= r["size"] - r["wrong_side"]
        assert r["full"] <= r["role"] <= r["kind"] <= r["n"]
    for z in records("incident_fit_pairs"):
        k = z["metric"]
        d = b[k] - a[k]
        assert z["delta_ppm"] == round(1e6 * d / a["n"])
        if k in ("kind", "role", "full"):
            assert z["up"] - z["down"] == d
    assert b["role"] > a["role"] and b["full"] < a["full"]
