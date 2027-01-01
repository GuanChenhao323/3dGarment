from tests.test_degree_forest_tables import records


def test_fixed_code_support_and_recovery():
    rows = records("incident_witness_scores")
    t = {(r["group"], r["arm"], r["new"]): r for r in rows}
    assert len(t) == len(rows) == 12
    for r in rows:
        assert (
            r["layout"] + r["one"] + r["multiple"]
            == r["shared"]
            == r["relaxed"]
            == r["directed"]
        )
        assert r["layout"] <= r["three"] <= r["shared"]
        assert r["local"] <= r["shared"]
    for r in records("incident_amounts_paths"):
        arm = r["arm"].split("_")[0]
        if r["control"] != "height_median" or arm not in ("pair", "incident"):
            continue
        a, b = (t[r["group"], arm, i] for i in (0, 1))
        assert b["directed"] == r["side_gain"]
        assert b["layout"] == r["new_pass"]
        assert a["directed"] - b["directed"] == r["retained"]
    for r in records("incident_amounts_scores"):
        if r["method"] in ("pair_layout", "incident_layout"):
            assert t[r["group"], r["method"].split("_")[0], 0]["layout"] == r["signed"]
    for arm, z in zip(
        ("pair", "incident"), ((14, 2, 13, 12), (17, 3, 16, 14)), strict=True
    ):
        p = t["all", arm, 1]
        assert tuple(p[k] for k in ("directed", "three", "local", "multiple")) == z
        q = t["novel", arm, 1]
        assert q["three"] == 0 and q["multiple"] == q["directed"] > 0
