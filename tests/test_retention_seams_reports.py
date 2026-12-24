from paper.plot_closure_transfer import read


def test_restoration_tradeoffs():
    scores = {(r["arm"], r["policy"]): r for r in read("retention_scores")}
    rows = {
        (r["arm"], r["policy"], r["subset"]): {
            k: int(v) for k, v in r.items() if k not in ("arm", "policy", "subset")
        }
        for r in read("retention_seams")
    }
    assert len(rows) == 24
    for r in read("retention_changes"):
        a, k = r["arm"], r["policy"]
        q = rows[a, k, "all"]
        src = rows[a, "projected", "all"]
        assert q["change"] == int(r["total"]) == q["net"] - src["net"]
        assert q["kept"] + q["lost"] == src["kept"]
        assert q["remaining"] + q["avoided"] == src["remaining"]
        assert sum(
            q[f] for f in ("both", "neither", "repair_only", "harm_only")
        ) == int(scores[a, k]["restored"])
        for name, v in q.items():
            assert v == rows[a, k, "complete"][name] + rows[a, k, "incomplete"][
                name
            ] + (int(scores[a, k]["rejected"]) if name == "n" else 0)
    assert rows["program", "own", "all"]["change"] == -88
    assert rows["geometry", "own", "all"]["change"] == -130
    assert all(int(r["pass"]) == 0 for r in read("retention_gate"))
