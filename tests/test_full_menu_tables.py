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


def test_new_graph_availability_and_restricted_bound():
    t = {(s["group"], s["arm"]): s for s in records("full_menu_scores")}
    assert len(t) == 35
    old = {(s["group"], s["arm"]): s for s in records("proposal_vote_scores")}
    reuse = {s["group"]: s for s in records("local_graph_support")}
    for (g, k), r in t.items():
        assert r["n"] >= r["stitches"] >= r["incidence"] >= r["oriented"] >= r["exact"]
        assert r["slots"] >= r["outside"]
        assert r["named"] <= r["complete"] <= r["n"] - r["failed"]
        if k in ("joint", "restricted"):
            assert not r["slots"]
        if g in ("missing", "novel_missing"):
            assert r["incidence"] == r["new"] and not r["lost"]
        else:
            assert r["incidence"] == old[g, "any"]["incidence"] + r["new"] - r["lost"]
            assert r["new"] <= r["outside"] + reuse[g]["found"]
            if k == "joint":
                assert all(
                    r[m] == old[g, k][m]
                    for m in ("stitches", "incidence", "oriented", "exact", "named")
                )
    pairs = records("full_menu_pairs")
    assert (
        len(pairs)
        == len({(r["group"], r["control"], r["metric"]) for r in pairs})
        == 90
    )
    for r in pairs:
        g, k, m = r["group"], r["control"], r["metric"]
        assert t[g, "count"][m] - t[g, k][m] == r["higher"] - r["lower"]
    (gate,) = records("full_menu_gate")
    a, j = t["all", "count"], t["all", "joint"]
    assert gate["draw"] == int(
        a["incidence"] >= j["incidence"] + 5
        and a["oriented"] >= j["oriented"]
        and a["named"] >= j["named"]
        and t["novel", "count"]["incidence"] >= t["novel", "joint"]["incidence"]
        and a["incidence"] > t["all", "restricted"]["incidence"]
    )
    for g, label in (("missing", "any_new"), ("novel_missing", "novel_new")):
        ns = [
            r["new"]
            for (sub, k), r in t.items()
            if sub == g and k not in ("joint", "restricted")
        ]
        assert max(ns) <= gate[label] <= sum(ns)
