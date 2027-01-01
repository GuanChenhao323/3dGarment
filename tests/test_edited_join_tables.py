from tests.test_degree_forest_tables import records


def test_affected_join_comparisons():
    rows = records("edited_join_scores")
    t = {(r["endpoint"], r["group"], r["arm"]): r for r in rows}
    assert len(t) == len(rows) == 28
    for (m, g, k), r in t.items():
        raw = t[m, g, k.split("_")[0] + "_raw"]
        assert r["verified_designs"] == r["verified_edits"] == 0
        assert r["edits"] == r["none"] + r["partial"] + r["mapped"]
        assert r["none"] >= r["rejected_edits"] and r["mapped"] >= r["oriented"]
        assert r["oriented"] >= r["role"] >= r["command"] >= r["correct_stable"]
        assert r["oriented"] >= r["satisfied"] >= r["stable"] >= r["correct_stable"]
        assert r["correct_stable_designs"] <= r["stable_designs"] <= r["designs"]
        assert all(
            r[f] == raw[f]
            for f in (
                "rejected_designs",
                "rejected_edits",
                "mapped",
                "oriented",
                "none",
                "partial",
            )
        )
        if k.endswith("_raw"):
            assert r["stable"] == r["satisfied"] and r["role"] == 0
    pairs = records("edited_join_pairs")
    assert len(pairs) == 32
    for r in pairs:
        m, g, f = r["endpoint"], r["group"], r["metric"]
        diff = t[m, g, r["arm"]][f] - t[m, g, r["control"]][f]
        assert diff == r["gain"] - r["loss"]
        assert abs(1e6 * diff / r["edits"] - r["delta_ppm"]) <= 0.51


def test_height_named_map_against_s465():
    maps = records("edited_join_maps")
    assert len(maps) == 4
    t = {
        (r["endpoint"], r["group"]): r
        for r in records("edit_address_capacity")
        if r["scope"] == "all" and r["stage"] == "pair"
    }
    for r in maps:
        a = t[r["endpoint"], r["group"]]
        assert r["named"] + r["both"] == a["full"]
        assert r["geometry"] + r["both"] >= r["oriented"]
        assert (
            sum(r[k] for k in ("geometry", "named", "neither", "both"))
            == r["edits"]
            == a["edits"]
        )
