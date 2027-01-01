from tests.test_degree_forest_tables import records


def compare_tables(name, ref, keys):
    rows = records(name + "_scores")
    pairs = records(name + "_pairs")
    table = {(r["arm"], r["group"], r["source"]): r for r in rows}
    assert len(table) == len(rows) == 32
    for r in records(ref + "_scores"):
        if r["source"] in keys:
            assert (
                dict(r, source=keys[r["source"]])
                == table[r["arm"], r["group"], keys[r["source"]]]
            )
    for (arm, g, src), r in table.items():
        assert (
            0
            <= r["k1"]
            <= r["k8"]
            <= r["k32"]
            <= r["directed"]
            == table[arm, g, "global"]["directed"]
            <= r["n"]
        )
        if g == "novel":
            for k in ("k1", "k8", "k32"):
                assert r[k] <= table[arm, "unseen", src][k] <= table[arm, "all", src][k]
    for p in pairs:
        a = p["arm"]
        k = "k" + str(p["budget"])
        m = table[a, "all", p["source"]][k] - table[a, "all", p["control"]][k]
        assert m == p["gain"] - p["loss"]
        assert p["groups"] == 325 and p["delta_ppm"] == m * 2000
    return table, pairs


def test_same_budget_contacts():
    t, p = compare_tables(
        "contact_shortlist", "incident_shortlist", {"image": "global"}
    )
    assert len(p) == 24
    for arm, n in (("pair", 136), ("incident", 139)):
        assert [
            t[arm, "all", src]["k8"]
            for src in ("global", "contact", "shift", "address")
        ] == [n, n + 4, n - 3, n + 8]
        assert not any(r["k32"] for (_, g, _), r in t.items() if g == "novel")
        key = {
            r["source"]: r
            for r in p
            if r["arm"] == arm and r["control"] == "global" and r["budget"] == 8
        }
        assert key["contact"]["lo_ppm"] < 0 < key["address"]["lo_ppm"]
