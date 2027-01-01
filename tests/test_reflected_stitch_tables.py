from tests.test_degree_forest_tables import records


def test_reproduce_s458_and_separate_changes():
    t = {
        (r["group"], r["arm"], r["resolution"]): r
        for r in records("reflected_stitch_scores")
    }
    assert len(t) == 24
    metrics = ("structure", "kind", "side", "full")
    groups = ("all", "unseen", "novel")
    checks = 0
    for y in records("transition_instruction_counts"):
        if (
            y["group"] in groups
            and y["pool"] == "height"
            and y["reader"] == "operations"
        ):
            s = t[y["group"], "original", y["resolution"]]
            checks += 1
            assert all(s[k] == y[k] for k in (*metrics, "n", "graph"))
    assert checks == 6
    for (g, a, m), s in t.items():
        assert (
            s["n"]
            >= s["graph"]
            >= s["structure"]
            >= s["kind"]
            >= s["side"]
            >= s["full"]
        )
        for k in metrics:
            assert s[k] - t[g, "original", m][k] == s[k + "_gain"] - s[k + "_loss"]
            assert s[k + "_gain"] + s[k + "_loss"] <= s["changed"]
            assert s[k] <= t[g, a, "sewn"][k]
    for r in records("reflected_stitch_gate"):
        assert r["draw"] == int(
            (r["sewn"] >= 5 or r["novel"] >= 2)
            and min(r["exact"], r["sewn_full"], r["exact_full"]) >= 0
        )


def test_mirror_occurrences_and_free_edges():
    rows = records("reflected_stitch_laws")
    assert len(rows) == 6
    for r in rows:
        assert r["eligible"] == r["fixed"] + r["distinct"]
        assert r["distinct"] == r["missing"] + r["partner"]
        assert r["missing"] == r["vacant"] + r["conflict"]
        assert (
            r["stitches"]
            >= r["eligible"]
            >= r["partner"]
            >= r["flip"]
            >= r["kind"]
            >= r["side"]
            >= r["amount"]
        )
        assert r["partner"] % 2 == 0
    for r in records("reflected_stitch_edits"):
        (z,) = [v for v in rows if v["source"] == "height" and v["group"] == r["group"]]
        assert (
            z["vacant"]
            == r["n"]
            >= r["pair"]
            >= r["flip"]
            >= r["kind"]
            >= r["side"]
            >= r["full"]
        )
