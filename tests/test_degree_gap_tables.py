from tests.test_degree_forest_tables import records


def test_legal_layout_competition():
    parent = {(r["group"], r["arm"]): r for r in records("degree_forest_scores")}
    rows = records("degree_gap_totals")
    assert len(rows) == len({(r["group"], r["scope"], r["arm"]) for r in rows}) == 16
    for r in rows:
        g, s, a = r["group"], r["scope"], r["arm"]
        ref = parent[g, a]
        j = parent[g, "joint"]
        assert r["n"] == j["n"] - (j["incidence"] if s == "missed" else 0)
        assert r["n"] == r["failed"] + sum(r[k] for k in ("wins", "ties", "loses"))
        assert r["failed"] == ref["failed"] == 0
        assert r["forced_incidence"] == r["n"]
        for k in ("wins", "ties", "loses"):
            assert r[k] >= r[k + "_behind"] >= 0
        assert r["loses"] == r["loses_behind"]
        assert r["gap_sum_micro"] >= -100 * r["n"]
        assert (
            abs(
                r["gap_sum_micro"]
                - r["initial_sum_micro"]
                + r["credit_sum_micro"]
                - r["gain_sum_micro"]
            )
            <= 3
        )
        if s == "all":
            for m in ("incidence", "oriented", "full"):
                assert r[m] == ref[m]
        if a == "joint":
            assert r["gain_sum_micro"] == r["credit_sum_micro"] == 0 and r["wins"] == 0
    pairs = records("degree_gap_paired")
    p = {(r["group"], r["scope"], r["control"]): r for r in pairs}
    assert len(p) == len(pairs) == 16
    for (g, s, c), r in p.items():
        assert r["missing"] == 0
        assert r["n"] == r["narrower"] + r["wider"] + r["ties"]
        if c == "both":
            assert r["narrower"] <= min(
                p[g, s, k]["narrower"] for k in ("joint", "shift")
            )
            assert r["wider"] >= max(p[g, s, k]["wider"] for k in ("joint", "shift"))
