from tests.test_degree_forest_tables import records


def test_conditions():
    rows = records("reference_prefix_scores")
    tab = {(r["group"], r["subset"], r["arm"]): r for r in rows}
    assert len(tab) == len(rows) == 36
    old = {
        (r["group"], r["arm"]): r
        for r in records("count_prefix_scores")
        if r["budget"] == 1
    }
    for (g, s, a), r in tab.items():
        assert (
            r["full"]
            <= r["directed"]
            <= r["kind"]
            <= r["oriented"]
            <= r["incidence"]
            <= r["real3"]
            <= r["both"]
            <= r["valid"]
            <= r["n"]
        )
        assert r["kind"] <= r["real5"] <= r["real3"]
        assert r["decoded"] + r["range"] + r["reused"] == (
            r["n"] if a.startswith("ref") else 0
        )
        if s == "all":
            for k, v in r.items():
                if isinstance(v, int):
                    assert v == tab[g, "seen5", a][k] + tab[g, "missing5", a][k]
                    if (g, a) in old and k in old[g, a]:
                        assert v == old[g, a][k]
            assert tab[g, "seen5", a]["n"] == old[g, "expanded"]["trained5"]
        if s == "missing5" and a == "ref5":
            assert r["reused"] == 0
    pairs = records("reference_prefix_pairs")
    assert len(pairs) == 54
    for r in pairs:
        a, b = (tab[r["group"], "all", r[k]] for k in ("arm", "control"))
        m = r["metric"]
        assert r["gain"] - r["loss"] == a[m] - b[m]
    (row,) = records("reference_prefix_gate")
    x, y, z = (tab["unseen", "all", k] for k in ("empty", "ref3", "ref5"))
    assert row["directed"] == z["directed"] - y["directed"]
    assert row["order"] == z["oriented"] - y["oriented"]
    assert row["structural"] == y["oriented"] - x["oriented"]
    assert row["predict_ops"] == int(row["directed"] >= 5 and row["order"] >= 0)
    assert row["predict_structure"] == int(row["structural"] >= 10)
