from tests.test_plan_evidence_tables import read


def test_window_scores_bind_the_same_drawings_and_readers():
    old = {(r["group"], r["arm"], r["reader"]): r for r in read("mixture_scores")}
    rows = {(r["group"], r["arm"], r["reader"]): r for r in read("window_programs")}
    assert len(rows) == 96
    for (g, a, k), z in rows.items():
        if k in ("original", "independent", "shared"):
            assert z == old[g, a, k]
        if k == "numbers":
            for f in ("kind", "role", "edits_kind", "edits_role"):
                assert z[f] == old[g, a, "shared"][f]
        assert z["full"] <= z["role"] <= z["kind"] <= z["signed"] <= z["n"]
        assert z["edits_kind"] <= z["edits_role"] <= z["edits_full"] <= z["seams"]
    pairs = read("mixture_window_pairs")
    assert len(pairs) == 252
    (gate,) = read("window_gate")
    for t in pairs:
        a = rows[t["group"], t["arm"], t["reader"]]
        b = rows[t["group"], t["arm"], t["control"]]
        assert t["higher"] - t["lower"] == a[t["metric"]] - b[t["metric"]]
        assert t["delta"] == round((t["higher"] - t["lower"]) * 1000000 / a["n"])
        assert t["lo"] <= t["delta"] <= t["hi"]
        if (t["reader"], t["control"], t["metric"], t["group"]) == (
            "local",
            "original",
            "full",
            "novel",
        ):
            assert gate[t["arm"]] == t["higher"]
    a = rows["all", "height", "local"]
    b = rows["all", "height", "shared"]
    c = rows["all", "height", "original"]
    assert gate["full"] == int(
        a["full"] >= 5 + max(b["full"], c["full"]) and a["role"] >= c["role"]
    )
