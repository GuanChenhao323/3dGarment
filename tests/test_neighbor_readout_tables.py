from tests.test_degree_forest_tables import records


def test_neighbor_readout():
    totals = records("neighbor_readout")
    s = {(r["group"], r["policy"], r["method"]): r for r in totals}
    assert len(totals) == len(s) == 18
    old = {(r["group"], r["method"]): r for r in records("symmetric_scores")}
    label = {
        "program_emitted": "E",
        "program_procedure": "P",
        "geometry_procedure": "G",
    }
    for (g, p, m), r in s.items():
        assert r["n"] == {"all": 500, "unseen": 111}[g]
        assert r["gathers"] >= r["moved"] >= r["address_changes"] >= r["changed"]
        assert r["matched"] >= r["kind"] >= r["side"] >= r["correct"] >= 0
        assert r["n"] - r["generation_rejected"] >= r["complete"] >= r["full_rule"]
        assert r["failed"] == 0
        base = s[g, p, "contour"]
        for k in (
            "gathers",
            "matched",
            "kind",
            "side",
            "complete",
            "generation_rejected",
        ):
            assert r[k] == base[k]
        if m == "context":
            assert not r["different"]
        if g == "all" and m == "contour":
            ref = old["all", label[p] + "_contour"]
            for k in (
                "matched",
                "complete",
                "side",
                "kind",
                "full_rule",
                "correct",
                "generation_rejected",
            ):
                assert ref[k] == r[k]
    pairs = records("neighbor_readout_pairs")
    assert len(pairs) == 12
    for r in pairs:
        a = s[r["group"], r["policy"], "context"]
        b = s[r["group"], r["policy"], r["control"]]
        assert r["win"] + r["lose"] + r["tie"] == r["n"]
        assert r["win"] - r["lose"] == a["full_rule"] - b["full_rule"]
        assert r["gain"] - r["loss"] == a["correct"] - b["correct"]
        assert r["win"] <= r["gain"] and r["lose"] <= r["loss"]
        assert r["win"] + r["lose"] <= b["different"]
    flags = {}
    for k, field in zip(
        label, ("emitted", "program_lookup", "geometry_lookup"), strict=True
    ):
        a, b, c = [
            s["all", k, j]["full_rule"] for j in ("contour", "context", "reverse")
        ]
        flags[field] = int(b > max(a, c) if field == "emitted" else b >= a)
    assert records("neighbor_readout_gate") == [
        {**flags, "execute": int(all(flags.values()))}
    ]
