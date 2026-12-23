from tests.test_boundary_beam_reports import read
from tests.test_ring_credit_reports import cells


def test_cross_stage_changes():
    rows = read("graph_reserve_changes")
    data = {(r["subset"], r["method"], r["stage"], r["event"]): r for r in rows}
    counts = cells("graph_reserve")
    assert len(data) == len(rows) == 108
    events = ("gain", "loss", "kept", "miss")
    for (tag, m, stage, ev), z in data.items():
        assert int(z["cases"]) == sum(int(z[k]) for k in events)
        if tag == "all":
            for field in ("cases", *events):
                assert int(z[field]) == sum(
                    int(data[s, m, stage, ev][field]) for s in ("novel", "familiar")
                )
        if tag == "familiar" or ev != "gain":
            continue
        group = [data[tag, m, stage, k] for k in events]
        assert sum(int(row["cases"]) for row in group) == int(z["n"])
        for name, side in ((m, "gain"), ("cyclic", "loss")):
            t = counts[tag, name]
            assert int(t["four_" + stage]) == sum(
                int(row["cases"]) for row in group if row["event"] in (side, "kept")
            )
            assert int(t["four_" + z["next"]]) == sum(
                int(row[side]) + int(row["kept"]) for row in group
            )


def test_paper_counts_on_fixed_winner():
    from pathlib import Path

    text = (Path(__file__).resolve().parents[1] / "paper" / "manuscript.md").read_text(
        encoding="utf8"
    )
    counts = cells("graph_reserve")
    for t, label in (("all", "all 500"), ("novel", "42 unfamiliar")):
        a, b = [counts[t, m] for m in ("cyclic", "reserve")]
        assert label in text
        assert f"from {a['four_graph']} to {b['four_graph']} graphs" in text
    a, b = [counts["all", m] for m in ("cyclic", "reserve")]
    assert f"from {a['four_exact']} to {b['four_exact']} boundaries" in text
    rows = {
        r["event"]: r
        for r in read("graph_reserve_changes")
        if r["method"] == "reserve" and r["subset"] == "all" and r["stage"] == "graph"
    }
    assert f"{rows['kept']['loss']} designs lost a correct boundary" in text
