from tests.test_degree_forest_tables import records


def test_held_counts():
    s = {(r["group"], r["method"]): r for r in records("seam_count_scores")}
    old = {(r["group"], r["method"]): r for r in records("seam_edits_scores")}
    assert len(s) == 12
    for (g, k), r in s.items():
        assert r["n"] == {"all": 500, "unseen": 111, "novel": 42, "active": 34}[g]
        if g != "active" and k != "fixed":
            z = old[g, k]
            for m in z.keys() & r.keys():
                assert z[m] == r[m]
        if k == "fixed" and r["n"] == r["valid"]:
            assert r["stitches"] == s[g, "late"]["stitches"]
    pairs = records("seam_count_pairs")
    assert len(pairs) == 88
    for r in pairs:
        g, m, k = r["group"], r["metric"], r["control"]
        assert s[g, "fixed"][m] - s[g, k][m] == r["sum"]
        if m not in ("item_loss", "typed_edits", "hits"):
            assert r["higher"] - r["lower"] == r["sum"]
        if g == "all" and k == "joint":
            (z,) = [
                v
                for v in pairs
                if v["group"] == "active" and v["metric"] == m and v["control"] == k
            ]
            for field in ("higher", "lower", "sum"):
                assert r[field] == z[field]
    (gate,) = records("seam_count_gate")
    n = s["novel", "fixed"]["incidence"]
    assert gate["novel"] == int(
        n >= max(2 + s["novel", "late"]["incidence"], s["novel", "joint"]["incidence"])
    )
    assert gate["advance"] == gate["novel"] * gate["order"] * gate["program"]


def test_tradeoff():
    seq = records("seam_edits_direction")
    assert len(seq) == 10
    for g in ("all", "novel"):
        sub = [r for r in seq if r["group"] == g]
        assert sum(r["n"] for r in sub) == (500 if g == "all" else 42)
        for r in sub:
            assert (
                abs(
                    r["expected_pair_cost_millionths"]
                    + r["expected_item_gain_millionths"]
                    - r["penalty_saved_millionths"]
                )
                <= 1
            )
        for z in records("seam_edits_pairs"):
            if (z["group"], z["arm"], z["control"]) != (g, "joint", "late"):
                continue
            if z["metric"] in (
                "item_loss",
                "pair_loss",
                "hits",
                "both",
                "incidence",
                "oriented",
                "named",
            ):
                assert sum(r[z["metric"] + "_delta"] for r in sub) == z["sum"]
        if g == "all":
            assert [r["n"] for r in sub] == [29, 5, 16, 0, 450]


def test_summary_and_figure():
    from pathlib import Path

    from paper.plot_seam_edits import figure

    root = Path(__file__).resolve().parents[1]
    assert (root / "paper/seam_edits.svg").read_text(encoding="utf8") == figure()
    rows = {r["method"]: r for r in records("seam_edits_scores") if r["group"] == "all"}

    def errors(r):
        hits, rem = divmod(r["pred"] + r["target"] - r["typed_edits"], 2)
        assert not rem
        return r["pred"] - hits, r["target"] - hits

    fp, fn = errors(rows["height"])
    a, b = errors(rows["joint"])
    assert (fp - a, b - fn) == (249, 78)
    md = (root / "paper/manuscript.md").read_text(encoding="utf8")
    assert (
        f"{fp - a} fewer false positive stitches than Height while missing {b - fn} more"
        in md
    )
    assert (
        f"{rows['joint']['incidence']} complete multigraphs instead of {rows['height']['incidence']}"
        in md
    )
