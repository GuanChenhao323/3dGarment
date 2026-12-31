from tests.test_degree_forest_tables import records


def test_quotient_tables():
    rows = records("panel_quotient")
    t = {(r["group"], r["arm"], r["range"]): r for r in rows}
    assert len(rows) == len(t) == 36
    keys = ("components", "loops", "seams", "search", "yes", "unresolved")
    for prior in records("panel_embedding"):
        g, k, d = prior["group"], prior["arm"], prior["range"]
        if (g, k, d) not in t:
            continue
        r = t[g, k, d]
        assert prior["wrong"] == r["eligible"] == sum(r[m] for m in keys)
        assert prior["signed"] == r["attach"]
        assert 0 <= r["overlap"] <= min(r["yes"], r["attach"])
        assert r["union"] == r["attach"] + r["yes"] - r["overlap"]
        assert (
            r["union"] <= r["upper"] <= min(r["union"] + r["unresolved"], r["eligible"])
        )
        assert r["max_states"] <= 20000
        if d == "all":
            assert prior["n"] == r["n"]
            for m in (*keys, "eligible", "attach", "overlap", "union", "upper"):
                assert sum(t[g, k, v][m] for v in ("under", "over")) == r[m]
    gate = records("panel_quotient_gate")
    assert len(gate) == 2
    for v in gate:
        k = v["arm"]
        for m in ("union", "upper"):
            assert v[m] == int(
                all(
                    t[g, k, "all"][m] * f >= t[g, k, "all"]["eligible"]
                    for g, f in (("all", 4), ("novel", 2))
                )
            )
        assert v["union"] == v["upper"]
