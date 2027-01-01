from tests.test_degree_forest_tables import records


def test_joint_witness_counts():
    rows = records("retained_count_witnesses")
    t = {(r["group"], r["prior"]): r for r in rows}
    assert len(rows) == len(t) == 12
    for r in rows:
        assert r["cases"] <= r["n"]
        assert r["fixed"] <= r["supported"] <= r["errors"]
        assert r["all_fixed"] + r["unresolved"] <= r["cases"]
        assert r["joint_cases"] + r["forced_limit"] <= r["local_cases"]
        assert r["joint_local"] <= r["local"] <= r["supported"]
        assert r["local_positive"] <= r["positive"] <= r["supported"]
        assert r["reversed"] <= r["local"]
        if r["prior"] == "all":
            for k in r.keys() - {"group", "prior"}:
                assert r[k] == sum(
                    t[r["group"], part][k] for part in ("solved", "rejected")
                )
    for z in records("cover_count_errors"):
        if z["method"] == "local" and z["subset"] == "retained":
            s = t[z["group"], "solved"]
            assert s["errors"] == z["old"] and s["local"] == z["prefers_truth"]
            assert s["supported"] == z["supported"]


def test_incumbent_mass():
    rows = records("cover_count_concentration")
    assert len(rows) == 16
    for z in records("cover_count_sizes"):
        sub = {r["category"]: r for r in rows if r["group"] == z["group"]}
        assert sub["plan"]["n"] == z["mode_gt_half"]
        assert sum(r["n"] for r in sub.values()) == z["n"]
        assert sub["reject"]["n"] == z["n"] - z["solved"]
        assert sub["plan"]["changed"] == sub["pairs"]["changed"] == 0
        for r in sub.values():
            assert r["wrong_right_set"] <= r["right_set"] <= r["n"]
            assert r["wrong_retained_right_set"] <= r["wrong_retained"]
