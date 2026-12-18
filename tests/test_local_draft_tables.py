import csv
from pathlib import Path

from grade_local_draft_guidance import decision


def rows(stem):
    with Path(f"reports/local_draft_{stem}.csv").open(newline="") as f:
        return [
            {k: int(v) if v.removeprefix("-").isdigit() else v for k, v in x.items()}
            for x in csv.DictReader(f)
        ]


def test_complete_partition():
    r = rows("failures")
    for k, n, m in (("program", 126, 64), ("geometry", 141, 63)):
        for axis in ("stage", "reason"):
            a = [v for v in r if v["arm"] == k and v["axis"] == axis]
            assert sum(x["n"] for x in a) == 500
            assert sum(x["complete"] for x in a) == n
            assert sum(x["joint"] for x in a) == m
            assert all(
                x["joint"] <= x["verified"] <= x["complete"] == x["n"] - x["incomplete"]
                for x in a
            )
            assert all(
                not x["complete"] or x["reason"] in ("feasible", "correct") for x in a
            )


def test_changes():
    r = rows("scores")
    assert [decision(r)] == rows("gate")
    z = {(x["support"], x["method"]): x for x in r}
    assert len(z) == 40
    for t in rows("pairs"):
        k, v = t["method"], t["metric"]
        assert z["all", k][v] - z["all", "joint"][v] == t["gain"] - t["loss"]
        assert t["ppm"] == 2000 * (t["gain"] - t["loss"])
    for x in r:
        assert x["before"] <= x["after"] <= x["votes"] - x["missing"]
        assert (
            x["exact"]
            <= x["oriented"]
            <= x["incidence"]
            <= x["both"]
            <= x["valid"]
            <= x["n"]
        )
        for a in ("panel", "link"):
            assert x[a + "_gain"] + x[a + "_loss"] <= x[a + "_changed"]
