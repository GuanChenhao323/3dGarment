"""Check stage counts and greedy diagnostics against all S98 bounds."""

from tests.test_boundary_beam_reports import read


def test_stages():
    limits = {v["subset"]: v for v in read("visual_cross_limits")}
    rows = read("visual_stages")
    data = {(r["subset"], r["set"]): r for r in rows}
    assert len(rows) == len(data) == 15
    for (t, m), r in data.items():
        z = {k: int(v) for k, v in r.items() if k not in ("subset", "set")}
        assert z["earlier"] + z["both"] == z["n"]
        assert (
            z["original"]
            + sum(z[k] for k in ("either", "ease_only", "gather_only", "joint"))
            == z["both"]
        )
        assert z["original"] + z["either"] + z["ease_only"] == z["ease"]
        assert z["original"] + z["either"] + z["gather_only"] == z["gather"]
        if m != "baseline":
            assert limits[t][m + "_amount"] == r["original"]
            assert limits[t][m + "_direction"] == r["both"]
        for k in ("original", "gather", "ease", "both"):
            assert int(data[t, "baseline"][k]) <= z[k] <= int(data[t, "cross"][k])
    for row in read("visual_stages_selected"):
        t = row["subset"]
        assert row["amount"] == data[t, "cross"]["original"]
        assert all(
            int(data[t, "baseline"]["original"]) <= int(row[k]) <= int(row["amount"])
            for k in ("graph", "exact", "kind", "direction")
        )
    paired = read("visual_stages_pairs")
    assert len(paired) == 57
    for r in paired:
        t = r["subset"]
        assert int(data[t, r["set"]][r["relaxed"]]) - int(
            data[t, "baseline"]["original"]
        ) == int(r["gain"])


def test_extra_partition():
    rows = read("visual_stages_extra")
    data = {(r["subset"], r["first"], r["category"]): int(r["hits"]) for r in rows}
    assert len(rows) == len(data) == 90
    for (t, f, c), v in data.items():
        if f == "any":
            assert v == sum(
                data[t, k, c] for k in ("graph", "exact", "kind", "direction", "amount")
            )
        if c == "any":
            assert v == sum(
                data[t, f, k] for k in ("layout", "reader", "either", "joint")
            )
    assert data["all", "any", "any"] == 7


def test_figure():
    from experiments.structure.plot_visual_cross import ROOT, figure

    assert (ROOT / "paper" / "visual_cross.svg").read_text(encoding="utf8") == figure()
