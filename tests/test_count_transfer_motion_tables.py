import csv
from collections import Counter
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


def test_motion_partition():
    scores = {
        r["arm"]: r for r in records("count_transfer_scores") if r["group"] == "all"
    }
    rows = records("count_transfer_stops")
    assert len(rows) == len({(r["original"], r["aligned"]) for r in rows})
    for key, name in (("original", "predicted"), ("aligned", "aligned")):
        t = Counter()
        for r in rows:
            t[r[key]] += r["n"]
        z = scores[name]
        assert sum(t.values()) == z["n"] == 500
        assert t["incomplete"] == z["n"] - z["complete"]
        assert t["wrong_program"] == z["complete"] - z["full_rule"]
        assert t["joint"] == z["joint"]
    motion = records("count_transfer_motion")
    assert sum(r["n"] for r in motion) == t["seams"]
    assert sum(r["n"] for r in motion if r["new"]) == sum(
        r["n"]
        for r in rows
        if r["original"] == "wrong_program" and r["aligned"] == "seams"
    )
    assert all(r["new"] in (0, 1) for r in motion)
    for k in ("emitted", "reference"):
        assert all(
            r[k] in ("r10", "r15", "r20", "r30", "more", "infeasible") for r in motion
        )
