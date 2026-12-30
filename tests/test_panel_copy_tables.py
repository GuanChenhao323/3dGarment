from tests.test_degree_forest_tables import records


def test_profile_partition():
    base = {
        (v["group"], v["arm"], v["metric"]): v for v in records("occupancy_distance")
    }
    rows = records("panel_copy_limit")
    table = {(r["group"], r["arm"], r["mode"]): r for r in rows}
    assert len(rows) == len(table) == 24
    for (g, a, m), r in table.items():
        ref = base[g, a, "oriented"]
        assert r["n"] == ref["n"] == r["equal"] + r["reject"] + r["wrong"]
        assert r["reject"] == ref["reject"]
        assert r["under"] + r["over"] == r["wrong"] == ref["panels"]
        assert (
            r["copy"] + r["delete"] + r["both"]
            == r["possible"]
            == r["wrong"] - r["absent"]
        )
        assert r["copy"] <= r["under"] and r["delete"] <= r["over"]
        assert r["missing"] >= r["absent"]
        assert (
            0
            <= r["upto1"]
            <= r["upto2"]
            <= r["possible"]
            <= min(r["matched"], r["shift"])
            <= r["wrong"]
        )
        assert r["matched"] - r["shift"] == r["gain"] - r["loss"]
        assert r["gain"] + r["loss"] <= r["absent"]
        if m != "sizes":
            v = base[g, a, m]
            assert r["already"] == v["correct"] + v["rewire"]
        for field in ("already", "possible", "matched", "shift"):
            assert r[field] >= table[g, a, "exact"][field]
