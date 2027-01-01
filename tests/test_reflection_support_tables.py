from tests.test_degree_forest_tables import records


def test_support_tracks_whole_program_results():
    actual = {
        (r["group"], r["arm"]): r
        for f in ["reflection_decoder_scores", "reflection_information_scores"]
        for r in records(f)
    }
    table = {
        (r["group"], r["arm"], r["subset"], r["resolution"], r["reader"]): r
        for r in records("reflection_support_scores")
    }
    assert len(table) == 108
    for (g, a, s, m, k), r in table.items():
        assert (
            r["n"]
            >= r["order"]
            >= r["kind"]
            >= r["side"]
            >= r["union"]
            >= max(r["path"], r["shared"])
            >= r["local"]
            >= r["compact"]
            >= r["median"]
        )
        if k == "menu":
            assert all(
                r[j] >= table[g, a, s, m, "operations"][j]
                for j in (
                    "kind",
                    "side",
                    "median",
                    "compact",
                    "local",
                    "shared",
                    "path",
                    "union",
                )
            )
        if s == "all" and k == "operations":
            z = actual[g, a]
            assert (
                r["n"] == z["n"]
                and r["order"] == z["order" if m == "sewn" else "exact"]
            )
            assert r["median"] == z["full" if m == "sewn" else "exact_full"]
            if m == "sewn":
                assert (r["kind"], r["side"]) == (z["kind"], z["side"])
        if s == "all":
            for j in (
                "order",
                "kind",
                "side",
                "median",
                "compact",
                "local",
                "path",
                "shared",
                "union",
            ):
                assert r[j] == sum(table[g, a, q, m, k][j] for q in ("new", "retained"))
    for d in records("reflection_support_gate"):
        t = table["novel", d["arm"], "all", "sewn", "menu"]
        assert (
            d["orders"] == t["order"] == d["no_label"] + d["no_amount"] + d["feasible"]
        )
        assert d["feasible"] == t["shared"] and d["no_label"] == t["order"] - t["side"]
        assert d["reader"] + d["vocabulary"] + d["amount"] == 1
        assert d["reader"] == int(t["order"] <= 2 * t["shared"])
