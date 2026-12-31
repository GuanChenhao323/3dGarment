from tests.test_degree_forest_tables import records


def test_retained_assembly():
    rows = records("panel_embedding")
    t = {(r["group"], r["arm"], r["range"]): r for r in rows}
    assert len(rows) == len(t) == 60
    links = records("panel_embedding_checks")
    x = {(v["group"], v["arm"], v["metric"], v["pass"]): v for v in links}
    assert len(x) == len(links) == 48
    for r in rows + links:
        assert r["reject"] + r["equal"] + r["wrong"] == r["n"]
        assert r["under"] + r["over"] == r["wrong"]
        assert r["equal"] >= r["graph"] >= 0
        assert (
            r["wrong"]
            >= r["stitches"]
            >= r["loose"]
            >= r["induced"]
            >= r["signed"]
            >= 0
        )
        for k in ("loose", "induced", "signed"):
            assert r[k + "_unresolved"] == 0
            assert r[k + "_max"] <= 100000
    for r in records("occupancy_distance"):
        if r["metric"] != "oriented" or r["contrast"] != "all":
            continue
        g, a = r["group"], r["arm"]
        z = t[g, a, "all"]
        assert (
            z["n"] == r["n"]
            and z["wrong"] == r["panels"]
            and z["reject"] == r["reject"]
            and z["graph"] == r["graph"]
        )
        for m in ("wrong", "under", "over", "stitches", "loose", "induced", "signed"):
            for u, v in (("one", "many"), ("under", "over")):
                assert t[g, a, u][m] + t[g, a, v][m] == z[m]
            if a != "joint":
                for k in ("t2", "complete", "procedure"):
                    assert x[g, a, k, 1]["n"] == r[k]
                    assert sum(x[g, a, k, j][m] for j in (0, 1)) == z[m]
    for r in records("panel_copy_limit"):
        z = t[r["group"], r["arm"], "all"]
        assert all(
            r[k] == z[k] for k in ("n", "equal", "over", "under", "wrong", "reject")
        )
    for row in records("panel_embedding_gate"):
        k = row["arm"]
        a, b = t["novel", k, "all"], t["all", k, "all"]
        assert (
            row["certain"]
            == row["possible"]
            == int(2 * a["signed"] >= a["wrong"] and 4 * b["signed"] >= b["wrong"])
        )
