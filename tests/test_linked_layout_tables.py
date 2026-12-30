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


def test_linked_ceiling():
    s = {(r["group"], r["arm"]): r for r in records("linked_layout_scores")}
    prev = {
        r["group"]: r for r in records("design_inventory_scores") if r["arm"] == "joint"
    }
    assert len(s) == 20
    for (g, k), r in s.items():
        assert r["n"] == prev[g]["n"]
        assert (
            r["n"] >= r["incidence"] >= r["oriented"] >= r["exact"] >= r["exact_full"]
        )
        assert r["oriented"] >= r["full"] >= r["exact_full"]
        assert 0 <= r["failed"] <= 3 * r["n"]
        for m in ("incidence", "oriented", "exact", "full", "exact_full", "named"):
            assert r[m] >= s[g, "joint"][m] == prev[g][m]
    p = records("linked_layout_pairs")
    assert len(p) == 60
    for r in p:
        g, k, m = r["group"], r["control"], r["metric"]
        a, b = s[g, "linked"], s[g, k]
        assert a[m] - b[m] == r["higher"] - r["lower"]
        assert abs((a[m] - b[m]) * 1e6 / a["n"] - r["delta"]) <= 0.500001
    (gate,) = records("linked_layout_gate")
    for k in ("ranked", "permuted"):
        a, b = s["all", "linked"], s["all", k]
        assert gate[k] == int(
            a["incidence"] >= b["incidence"] + 5
            and a["full"] >= b["full"]
            and s["novel", "linked"]["incidence"] >= s["novel", k]["incidence"]
        )
    assert gate["new"] == int(s["novel_missing", "linked"]["incidence"] > 0)
    assert gate["advance"] == gate["new"] * gate["ranked"] * gate["permuted"]
