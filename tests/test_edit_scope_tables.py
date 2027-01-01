from tests.test_degree_forest_tables import records


def test_proposals_and_address_bounds():
    capacity = {
        (r["endpoint"], r["group"], r["stage"]): r
        for r in records("edit_address_capacity")
        if r["scope"] == "all"
    }
    rows = records("edit_scope_scores")
    t = {(r["endpoint"], r["group"], r["method"], r["budget"]): r for r in rows}
    assert len(t) == len(rows) == 48
    for (mode, g, k, b), r in t.items():
        assert r["edits"] == capacity[mode, g, "pair"]["edits"]
        assert r["variables"] == capacity[mode, g, "variable"]["full"]
        assert r["eligible"] == capacity[mode, g, "pair"]["full"]
        assert r["design_hits"] <= r["with_offer"] <= r["designs"]
        assert r["design_hits"] <= r["observed"] <= min(r["shown"], r["hit"])
        assert r["hit"] <= r["eligible"] <= r["edits"]
        if k in ("panel", "hard", "hard_dictionary"):
            assert r["hit"] <= r["variables"]
        if b:
            assert r["shown"] <= b * r["with_offer"]
            assert r["hit"] <= t[mode, g, k, 3]["hit"]
            if k != "panel":
                pool = "hard_dictionary" if k == "hard" else "dictionary"
                assert r["hit"] <= t[mode, g, pool, 0]["hit"]
        if k in ("prior", "soft"):
            assert r["shown"] == t[mode, g, "pairs", b]["shown"]
    pairs = records("edit_scope_pairs")
    assert len(pairs) == 40
    for r in pairs:
        m, g, b = [r[x] for x in ("endpoint", "group", "budget")]
        a, c = [t[m, g, r[k], b] for k in ("method", "control")]
        assert r["gain"] - r["loss"] == a["hit"] - c["hit"]
        assert abs(1e6 * (r["gain"] - r["loss"]) / r["edits"] - r["delta_ppm"]) <= 0.51
    assert records("edit_scope_gate") == [
        {"soft": 0, "lookup": 0, "selected": "none", "execute": 0}
    ]
