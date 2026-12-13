from tests.test_completed_tables import rows


def test_blind_search():
    x = rows("contact_order_scores")
    y = rows("contact_order_moves")
    d = {(r["support"], r["input"], r["method"]): r for r in x}
    assert len(d) == len(x) == 34
    assert len(y) == len({(r["support"], r["input"], r["metric"]) for r in y}) == 170
    for (s, a, m), v in d.items():
        assert v["n"] == (112 if s == "all" else 16)
        assert (
            0
            <= v["exact"]
            <= v["beam_exact"]
            <= v["complete2"]
            <= v["panel2"]
            <= v["edges2"]
            <= v["panel1"]
            <= v["edges1"]
            <= v["n"]
        )
        assert v["exact"] <= v["count"] <= v["beam_count"] <= v["completed"] <= v["n"]
        if s == "all" and a != "internal":
            for k in list(v)[4:]:
                assert (
                    sum(
                        r[k]
                        for (group, arm, mode), r in d.items()
                        if group != "all" and arm == a and mode == m
                    )
                    == v[k]
                )
    for r in y:
        u, v = (d[r["support"], r["input"], m] for m in ("native", "contact"))
        k = r["metric"]
        assert r["gain"] + r["loss"] + r["tie"] == r["n"] == u["n"]
        assert r["gain"] - r["loss"] == v[k] - u[k]
        assert 0 <= r["gain"] <= v[k] and 0 <= r["loss"] <= u[k]
