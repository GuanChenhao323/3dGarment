from tests.test_degree_forest_tables import records


def test_gather_scores_against_original_and_paired_counts():
    scores = records("one_gather_scores")
    t = {(r["group"], r["method"]): r for r in scores}
    assert len(t) == len(scores) == 20
    for h in records("bundle_success_scores"):
        if h["method"] != "height":
            continue
        b = t[h["group"], "height"]
        assert all(h[m] == b[m] for m in ("named", "signed", "exact", "hits", "n"))
    for (g, k), r in t.items():
        h = t[g, "height"]
        assert r["designs"] >= r["requested"] >= r["answered"] >= r["sent_many"]
        assert r["hits"] == r["other_hits"] + r["asked_hit"]
        assert r["other_hits"] - h["other_hits"] == r["other_gain"] - r["other_loss"]
        assert r["named"] - h["named"] == h["answered_fail"] - r["answered_fail"]
        assert r["role_edits"] == 0 and r["changed"] <= r["answered"]
        if k == "single":
            assert r["other_gain"] == r["other_loss"] == 0
    pairs = records("one_gather_pairs")
    assert len(pairs) == 112
    for r in pairs:
        g, k, c, m = (r[f] for f in ("group", "method", "control", "metric"))
        diff = t[g, k][m] - t[g, c][m]
        if m != "other_hits":
            assert diff == r["gained_designs"] - r["lost_designs"]
        if g == "all":
            assert r["groups"] == 325 and r["delta_ppm"] == diff * 2000
    assert records("one_gather_gate") == [{"advance": 1, "prefer_all": 1}]
