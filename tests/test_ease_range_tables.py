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


def test_contact_evidence_in_supplement():
    from pathlib import Path

    text = (
        (Path(__file__).resolve().parents[1] / "paper" / "additional_experiments.md")
        .read_text(encoding="utf8")
        .split("## S325.")[1]
        .split("\n## ")[0]
    )
    rows = {
        (r["source"], r["arm"]): r
        for name in ("plans", "drawings")
        for r in records("contact_numbers_" + name)
        if r["group"] == "all"
    }
    for s in ("both", "pair", "geometry", "program"):
        k = "signed" if s in ("both", "pair") else "full_rule"
        line = (
            "| "
            + " | ".join(
                str(rows[s, a][k])
                for a in ("original", "joint", "separate", "blind", "shift")
            )
            + " |"
        )
        assert line in text
    assert (
        rows["program", "joint"]["three"] - rows["program", "original"]["three"] == 27
    )
    assert (
        "27 more individual instructions" in text
        and "recovered six losses and introduced two" in text
    )
