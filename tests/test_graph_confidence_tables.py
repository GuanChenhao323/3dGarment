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


def test_locked_selection():
    t = {(v["group"], v["arm"]): v for v in records("graph_confidence_scores")}
    frozen = {(v["group"], v["arm"]): v for v in records("proposal_vote_scores")}
    assert len(t) == 30
    for (g, k), r in t.items():
        assert r["n"] >= r["stitches"] >= r["incidence"] >= r["oriented"] >= r["exact"]
        if k in ("joint", "vote", "height"):
            assert all(frozen[g, k][m] == v for m, v in r.items())
        for m in ("stitches", "incidence", "oriented", "exact", "named"):
            assert r[m] <= frozen[g, "any"][m]
            if g == "all":
                assert (
                    sum(
                        t[sub, k][m]
                        for sub in ("complete", "assignment", "incompatible")
                    )
                    == r[m]
                )
    pairs = records("graph_confidence_pairs")
    assert (
        len(pairs)
        == len({(r["group"], r["control"], r["metric"]) for r in pairs})
        == 60
    )
    for r in pairs:
        g, k, m = r["group"], r["control"], r["metric"]
        assert t[g, "aligned"][m] - t[g, k][m] == r["higher"] - r["lower"]
    (gate,) = records("graph_confidence_gate")
    a, j = t["all", "aligned"], t["all", "joint"]
    assert gate["five"] == int(a["incidence"] >= 5 + j["incidence"])
    assert gate["preserve"] == int(
        a["named"] >= j["named"] and a["oriented"] >= j["oriented"]
    )
    assert gate["novel"] == int(
        t["novel", "aligned"]["incidence"] >= t["novel", "joint"]["incidence"]
    )
    assert gate["controls"] == int(
        a["incidence"] > max(t["all", k]["incidence"] for k in ("vote", "shift"))
    )
    assert (
        gate["draw"]
        == gate["five"] * gate["preserve"] * gate["novel"] * gate["controls"]
    )
