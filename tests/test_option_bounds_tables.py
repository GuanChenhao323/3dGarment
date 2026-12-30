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


def test_score_bounds():
    rows = records("option_bounds")
    t = {(r["group"], r["arm"]): r for r in rows}
    assert len(rows) == len(t) == 15
    for (g, k), r in t.items():
        assert r["n"] == {"all": 21, "miss": 13, "hit": 8}[g]
        assert r["n"] == sum(r[a] for a in ("unknown", "deficit", "tie", "ahead"))
        if g == "all":
            for a in ("unknown", "deficit", "tie", "ahead"):
                assert r[a] == t["hit", k][a] + t["miss", k][a]
        if k in ("joint", "shift", "local"):
            assert r["ahead"] == 0
        assert (
            t[g, "bounded"]["deficit"]
            <= t[g, "selective"]["deficit"]
            <= t[g, "local"]["deficit"]
        )
    scores = {
        r["arm"]: r for r in records("option_lift_scores") if r["group"] == "novel"
    }
    for k, r in scores.items():
        assert t["all", k]["tie"] >= r["incidence"]
    for r in records("option_bounds_pairs"):
        assert r["n"] == r["smaller"] + r["larger"] + r["tie"] + r["unknown"]
