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


def test_manuscript_bounds():
    from pathlib import Path

    paper = (Path(__file__).resolve().parents[1] / "paper" / "manuscript.md").read_text(
        encoding="utf8"
    )
    scores = {
        (r["group"], r["arm"]): r
        for r in records("occupancy_distance")
        if r["metric"] == "oriented"
    }
    gains = next(
        r
        for r in records("occupancy_contrast")
        if r["group"] == "all"
        and r["arm"] == "program"
        and r["metric"] == "oriented"
        and r["contrast"] == "gained"
    )
    assert (gains["panels"], gains["n"]) == (7, 37)
    assert "seven of its 37 T2 gains" in paper
    for a, n, k, counts in (
        ("geometry", 189, 3, (6, 28, 3, 24)),
        ("program", 182, 4, (3, 30, 4, 26)),
    ):
        t = scores["all", a]
        assert (t["correct"], t["rewire"]) == (n, k)
        r = scores["novel", a]
        z = next(
            x
            for x in records("panel_copy_limit")
            if x["arm"] == a and x["group"] == "novel" and x["mode"] == "sizes"
        )
        assert (r["reject"], r["panels"], r["capacity"], z["absent"]) == counts
        assert r["n"] - sum(counts[:3]) == 5
    assert (
        "only five drafts from each generator" in paper
        and "24 Geometry and 26 Program" in paper
    )
