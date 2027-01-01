from tests.test_degree_forest_tables import records


def test_all_transfer_denominators_and_gains():
    counts = {
        (r["group"], r["arm"]): r
        for r in records("one_gather_draw_scores")
        if r["reader"] == "tied" and r["stage"] == "final"
    }
    rows = records("tied_answer_transfer")
    t = {(r["group"], r["arm"]): r for r in rows}
    assert len(rows) == len(t) == 9
    for (group, arm), r in t.items():
        h = t[group, "hh"]
        assert counts[group, arm]["joint"] == r["joint"]
        assert counts[group, arm]["n"] == r["n"]
        assert (
            r["retained"]
            <= min(r["dxf"], r["mesh"])
            <= max(r["dxf"], r["mesh"])
            <= r["joint"]
        )
        assert r["retained"] - h["retained"] == r["gain"] - r["loss"]
        assert r["preserved_gain"] <= r["gain"]
        assert r["new_retained"] <= min(r["gain"], r["new_parents"])
        assert r["joint"] - r["retained"] <= sum(
            r[k] for k in ("structural_fail", "reference_fail", "issued_fail")
        )
        if arm != "hh":
            (pair,) = [
                x
                for x in records("one_gather_draw_pairs")
                if (x["reader"], x["group"], x["arm"], x["control"], x["metric"])
                == ("tied", group, arm, "hh", "joint")
            ]
            assert pair["higher"] == r["new_parents"]
