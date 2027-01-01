from tests.test_degree_forest_tables import records


def test_votes():
    old = {
        r["group"]: r
        for r in records("count_challenge_scores")
        if r["method"] == "height"
    }
    pool = {(r["group"], r["method"]): r for r in records("count_transition_scores")}
    rows = records("transition_vote_scores")
    t = {(r["group"], r["method"], r["policy"]): r for r in rows}
    assert len(t) == len(rows) == 24
    for (g, k, p), r in t.items():
        assert (
            r["available"] == pool[g, k]["added"]
            and r["available"] >= r["supported"] >= r["endorsed"]
        )
        assert r["n"] == r["valid"] == old[g]["n"]
        assert r["n"] >= r["has_three"] >= r["supported"]
        if p != "one":
            assert r["changed"] <= r["has_three"]
        for m in old[g].keys() - {"group", "method"}:
            assert r[m] <= pool[g, k][m]
    pairs = records("transition_vote_pairs")
    assert len(pairs) == 280
    for r in pairs:
        g, k, p, c, m = (
            r[q] for q in ("group", "method", "policy", "control", "metric")
        )
        a = t[g, k, p]
        b = old[g] if c == "height" else t[g, k, c]
        assert a[m] - b[m] == r["gain"] - r["loss"]
        if c == "height":
            assert r["gain"] + r["loss"] <= a["changed"]
            if m == "incidence":
                assert r["gain"] <= a["available"]
                if p == "three":
                    assert r["gain"] <= a["endorsed"]
        if g == "all":
            assert r["groups"] == 325 and r["delta_ppm"] == 2000 * (a[m] - b[m])


def test_vote_gate():
    t = {
        (r["group"], r["method"], r["policy"]): r
        for r in records("transition_vote_scores")
    }
    old = {
        r["group"]: r
        for r in records("count_challenge_scores")
        if r["method"] == "height"
    }
    for r in records("transition_vote_gate"):
        k = r["method"]
        n = t["novel", k, "three"]["incidence"]
        assert r["novel"] == int(
            n >= old["novel"]["incidence"] + 2
            and n > t["novel", k, "shift"]["incidence"]
        )
        for m in ("incidence", "oriented", "named"):
            assert r[m] == int(t["all", k, "three"][m] >= old["all"][m])
        assert r["advance"] == int(
            all(r[m] for m in ("novel", "incidence", "oriented", "named"))
        )
