from tests.test_degree_forest_tables import records


def test_range_calibration_controls_and_counts():
    old = {
        (r["group"], r["source"], r["arm"]): r
        for name in ("contact_numbers_plans", "contact_numbers_drawings")
        for r in records(name)
    }
    caps = {(r["group"], r["source"]): r for r in records("contact_centers_scores")}
    t = {(r["group"], r["source"], r["arm"]): r for r in records("ease_range_scores")}
    assert len(t) == 84
    for (g, s, a), r in t.items():
        assert (
            r["full"]
            <= r["direction"]
            == caps[g, s]["direction"]
            <= r["n"]
            == caps[g, s]["n"]
        )
        if a == "old_ease":
            assert caps[g, s]["ease"] == r["full"]
        if a in ("original", "joint", "separate"):
            assert (
                r["full"]
                == old[g, s, a][
                    "full_rule" if s in ("program", "geometry") else "signed"
                ]
            )
        if s in ("geometry", "program"):
            assert (
                t[g, s, "isolated"]["ease"]
                == t[g, s, "preserve"]["ease"]
                == t[g, s, "narrow"]["ease"]
            )
            assert t[g, s, "isolated"]["gather"] == t[g, s, "joint"]["gather"]
            assert t[g, s, "preserve"]["gather"] == t[g, s, "original"]["gather"]
    p = records("ease_range_pairs")
    assert len(p) == 72
    for r in p:
        g, s = r["group"], r["source"]
        a, b = t[g, s, r["arm"]], t[g, s, r["control"]]
        assert r["gain"] - r["loss"] == a["full"] - b["full"]
        assert round(1e6 * (a["full"] - b["full"]) / a["n"]) == r["delta_ppm"]
    gate = records("ease_range_gate")
    assert len(gate) == 12
    for r in gate:
        assert not (r["project"] or r["explained"])
        assert r["lost"] == caps["all", r["source"]]["loss"]
        assert r["recovered"] <= r["lost"]
    assert (
        t["all", "program", "narrow"]["full"]
        == t["all", "program", "separate"]["full"]
        == 69
    )
    assert t["all", "both", "isolated"]["full"] == 117
