import csv
from pathlib import Path


def read(name):
    with (Path(__file__).resolve().parents[1] / "reports" / (name + ".csv")).open(
        encoding="ascii"
    ) as f:
        return [
            {
                k: v
                if k in ("group", "kind", "site", "focus", "policy", "category")
                else int(v)
                for k, v in r.items()
            }
            for r in csv.DictReader(f)
        ]


def test_partitions():
    scores = {
        r["group"]: r
        for r in read("height_intervention_scores")
        if r["policy"] == "exact"
    }
    cases = {
        r["category"]: r
        for r in read("height_intervention_cases")
        if r["group"] == "all"
    }
    totals = {r["group"]: r for r in read("height_motion_designs")}
    assert len(totals) == 7
    for g, t in totals.items():
        assert t["n"] == sum(
            t[k]
            for k in (
                "incomplete",
                "free",
                "fixed",
                "closure",
                "coupled",
                "residual",
                "cut",
                "rematch",
                "other",
                "pass",
            )
        )
        assert t["r10"] == sum(
            t[k] for k in ("residual", "cut", "rematch", "other", "pass")
        )
        assert t["n"] - t["incomplete"] == sum(
            t[k] for k in ("r10", "r15", "r20", "r30", "more", "infeasible")
        )
        if g in scores:
            assert t["n"] == scores[g]["n"] and t["pass"] == scores[g]["joint"]
            assert t["n"] - t["incomplete"] == scores[g]["complete"]
        else:
            assert (t["n"], t["pass"]) == (cases[g]["n"], cases[g]["exact"])
    assert (
        sum(totals[g]["free"] for g in ("correct", "amount", "role", "mixed"))
        == totals["all"]["free"]
    )
    a = totals["all"]
    (x,) = read("height_motion_gate")
    assert x["fail"] == 85 == x["free"] + x["motion"] + x["inside"]
    assert x["motion"] == a["fixed"] + a["closure"] + a["coupled"]
    assert (x["focus"] == "coordinates") == (a["free"] >= 43)


def test_sites():
    sites = read("height_motion_sites")
    assert len(sites) == len({(x["group"], x["kind"], x["site"]) for x in sites}) == 27
    cases = read("height_intervention_cases")
    for x in sites:
        assert 0 <= x["free"] <= x["fixed"] <= x["bad"] <= x["total"]
        assert x["closure"] + x["fixed"] <= x["bad"]
    for g in ("all", "unseen", "novel"):
        for k in ("role", "amount"):
            assert sum(
                x["total"] for x in sites if x["group"] == g and x["site"] == k
            ) == sum(x[k + "_sites"] for x in cases if x["group"] == g)
