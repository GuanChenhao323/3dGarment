import csv
from pathlib import Path


def records(name):
    with (
        Path(__file__)
        .resolve()
        .parents[1]
        .joinpath("reports", name + ".csv")
        .open(encoding="utf8") as f
    ):
        return [
            {k: int(v) if v.lstrip("-").isdigit() else v for k, v in r.items()}
            for r in csv.DictReader(f)
        ]


def test_simultaneous_against_both_controls():
    rows = records("simultaneous_transfer_scores")
    t = {(r["group"], r["scope"], r["arm"]): r for r in rows}
    assert len(rows) == len(t) == 30
    geom = {(r["group"], r["arm"]): r for r in records("boundary_geometry_scores")}
    pre = {(r["group"], r["arm"]): r for r in records("command_count_scores")}
    for (g, s, k), r in t.items():
        assert r["program"] == pre[g, k]["full" if s == "sewn" else "exact_full"]
        assert (
            r["joint"]
            == geom[g, "joint_" + ("predicted" if k == "emitted" else k)]["joint"]
        )
        assert (
            r["n"] >= r["program"] >= r["own"] >= r["physical"] >= r["cut"] >= r["both"]
        )
        assert (
            r["program"]
            == r["own_fail"] + r["transfer_fail"] + r["cut_fail"] + r["cut"]
        )
        assert r["cut"] == r["opportunity"] + r["both"]
        assert r["opportunity"] == r["incomplete"] + r["disagreement"] + r["downstream"]
        assert r["joint"] == r["joint_only"] + r["both"]
        assert r["cut"] <= t[g, "sewn", k]["cut"]
    pairs = records("simultaneous_transfer_moves")
    assert len(pairs) == 120
    for r in pairs:
        g, s, k, m = r["group"], r["scope"], r["arm"], r["metric"]
        assert t[g, s, k][m] - t[g, s, "mode"][m] == r["higher"] - r["lower"]
        assert r["new"] >= r["retained"] >= r["both"] >= 0
        assert r["retained"] - r["both"] <= r["higher"]
    a = t["all", "sewn", "aligned"]
    assert [
        a[k] for k in ("program", "own", "physical", "cut", "joint", "incomplete")
    ] == [122, 95, 95, 92, 82, 10]
    assert records("simultaneous_transfer_gate") == [{"next": "ties"}]
