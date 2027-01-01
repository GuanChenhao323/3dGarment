from tests.test_degree_forest_tables import records


def test_consensus_reproduces_parent_and_bounds_all_policies():
    prev = {
        (r["group"], r["resolution"]): r
        for r in records("reflected_stitch_scores")
        if r["arm"] == "original"
    }
    laws = {
        r["group"]: r
        for r in records("reflected_stitch_laws")
        if r["source"] == "height"
    }
    for r in records("reflected_consensus_support"):
        t = laws[r["group"]]
        assert (2 * r["eligible"], 2 * r["pairs"], 2 * r["numeric"]) == (
            t["flip"],
            t["flip"] - t["amount"],
            t["side"] - t["amount"],
        )
        assert (
            r["viable"]
            <= r["affected"]
            == r["first"]
            == r["second"]
            <= r["n"]
            == t["n"]
        )
        assert r["max_choices"] <= 4096 and r["capped"] == 0
    rows = {
        (r["group"], r["arm"], r["resolution"]): r
        for r in records("reflected_consensus_scores")
    }
    assert len(rows) == 36
    for (g, a, m), r in rows.items():
        b, u = prev[g, m], rows[g, "bound", m]
        if a == "original":
            assert all(b[k] == x for k, x in r.items())
        assert r["structure"] == b["structure"] >= r["kind"] >= r["side"] >= r["full"]
        for k in ("structure", "kind", "side", "full"):
            assert r[k] - b[k] == r[k + "_gain"] - r[k + "_loss"]
            assert r[k + "_gain"] <= u[k + "_gain"] and u[k + "_loss"] == 0
    for r in records("reflected_consensus_gate"):

        def net(g, m, k, arm=r["arm"]):
            return rows[g, arm, m][k] - prev[g, m][k]

        a, b, c, d = (
            net("all", "sewn", "full"),
            net("novel", "sewn", "full"),
            net("all", "exact", "full"),
            net("all", "sewn", "side"),
        )
        assert (a, b, c, d) == tuple(
            r[k] for k in ("sewn_full", "novel_full", "exact_full", "sewn_side")
        )
        assert r["eligible"] == int((a >= 5 or b >= 2) and min(c, d) >= 0)
        assert a == b == c == 0
