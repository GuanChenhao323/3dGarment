from tests.test_degree_forest_tables import records


def test_inventory():
    old = {
        (v["group"], v["arm"]): v
        for v in records("panel_copy_limit")
        if v["mode"] == "sizes"
    }
    rows = records("outline_width")
    index = {(v["group"], v["arm"], v["scope"], v["mode"], v["mm"]): v for v in rows}
    assert len(rows) == len(index) == 144
    for (g, a, s, m, h), v in index.items():
        o = old[g, a]
        assert (v["n"], v["rejected"]) == (o["n"], o["reject"])
        n = {"all": o["n"] - o["reject"], "wrong": o["wrong"], "absent": o["absent"]}[s]
        assert n == v["valid_subset"] >= v["blocked"] >= v["missing_blocked"]
        assert v["targets"] >= v["excluded"] >= v["blocked"]
        assert v["missing_sizes"] >= v["missing_excluded"] >= v["missing_blocked"]
        assert v["excluded"] >= v["missing_excluded"]
        if s != "all":
            assert v["missing_sizes"] == o["missing"]
            for k in ("missing_blocked", "missing_excluded"):
                assert v[k] == index[g, a, "wrong", m, h][k]
        for k in ("blocked", "excluded", "missing_blocked", "missing_excluded"):
            assert index[g, a, s, m, 3][k] >= v[k] >= index[g, a, s, m, 20][k]
            assert index[g, a, s, "rigid", h][k] >= index[g, a, s, "scale", h][k]
            assert index[g, a, "all", m, h][k] >= v[k] >= index[g, a, "absent", m, h][k]
    pairs = records("outline_width_pairs")
    assert len(pairs) == 24
    for v in pairs:
        g, h, m = v["group"], v["mm"], v["mode"]
        assert (
            v["n"]
            >= v["both_valid"]
            >= v["both_wrong"]
            >= v["each"]
            >= v["union_blocked"]
        )
        assert v["targets"] >= v["union_blocked"]
        for a in ("geometry", "program"):
            assert v["each"] <= v[a] <= index[g, a, "wrong", m, h]["blocked"]
        assert v["each"] >= v["geometry"] + v["program"] - v["both_wrong"]
