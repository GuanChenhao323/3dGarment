from tests.test_boundary_beam_reports import read


def test_subdivision_counts():
    data = read("free_competition")
    rows = {(r["drawing"], r["subset"], r["variant"]): r for r in data}
    assert len(data) == len(rows) == 60
    for (k, sub, v), r in rows.items():
        a = rows[k, sub, "original"]
        assert r["n"] == a["n"]
        assert int(r["signed"]) <= int(r["complete"]) <= int(r["n"])
        assert int(r["count_change"]) <= int(r["changed"]) <= int(r["n"])
        for t in ("signed", "complete"):
            gains, losses = int(r[t + "_gain"]), int(r[t + "_loss"])
            assert gains - losses == int(r[t]) - int(a[t])
            assert gains + losses <= int(r["changed"])
        if v == "original":
            assert int(r["changed"]) == 0
        if sub == "lost_order":
            assert int(r["n"]) == 6
    reasons = read("free_obstacles")
    assert len(reasons) == 12
    for r in reasons:
        b = rows[r["drawing"], r["subset"], "sewn"]
        assert r["n"] == b["n"] and r["signed"] == b["signed"]
        assert sum(
            int(r[k])
            for k in ("rejected", "order", "panel", "positive", "tied", "signed")
        ) == int(r["n"])
        assert int(r["gap_above_two"]) <= int(r["positive"])
