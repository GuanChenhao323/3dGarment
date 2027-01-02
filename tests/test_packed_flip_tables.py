from tests.test_degree_forest_tables import records


def test_same_addresses_and_replayed_scores():
    rows = records("packed_flip_scores")
    t = {(r["group"], r["arm"], r["source"], r["mode"]): r for r in rows}
    assert len(rows) == len(t) == 36
    blind = {(r["group"], r["arm"]): r for r in records("packed_image_scores")}
    diag = {
        (r["group"], r["arm"]): r
        for r in records("packed_intervention_scores")
        if r["stage"] == "pairs"
    }
    for (g, a, s, m), r in t.items():
        ref = (diag if s == "pairs" else blind)[g, a]
        base = t[g, a, s, "head"]
        assert r["n"] == ref["n"]
        assert r["changes"] <= r["predicted"]
        assert r["correct"] <= r["common"] <= min(r["predicted"], r["target"])
        if s == "pairs":
            assert r["common"] == r["predicted"] == r["target"]
        for k in ("common", "predicted", "target"):
            assert r[k] == base[k]
        for k in ("oriented", "full"):
            assert ref[k] == base[k]
            assert r[k] - ref[k] == r["gain_" + k] - r["loss_" + k]
        assert r["full"] <= r["oriented"] <= ref["sewn_order"]
        if m == "head":
            assert not r["changes"]
        if g == "all":
            assert r["target"] == 14266
