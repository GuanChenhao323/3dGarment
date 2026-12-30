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


def test_assignment_and_cost():
    rows = records("scale_exchange")
    a, r, d, u = rows
    assert (a["n"], a["grid"], a["joint"], a["miss"]) == (500, 202, 124, 78)
    for k in a:
        if k != "group":
            assert a[k] == r[k] + u[k] and d[k] <= r[k]
    for x in rows:
        assert x["grid"] == x["joint"] + x["miss"]
        assert 0 <= x["any"] <= x["pool"] <= x["miss"]
        assert x["ease"] + x["gather"] - x["both"] <= x["miss"]
        assert x["rescued"] <= x["gain"] and x["broken"] <= x["loss"]
    scores = {x["arm"]: x for x in records("scale_set_scores") if x["group"] == "all"}
    edits = records("scale_edits")
    for arm, v in scores.items():
        c = {x["edits"]: x["n"] for x in edits if x["arm"] == arm}
        assert sum(c.values()) == 500 and c[-1] == 500 - v["grid"] and c[0] == v["full"]
    dist = records("scale_permutation")
    n = sum(x["count"] for x in dist)
    mean = sum(x["count"] * x["success"] for x in dist)
    tail = sum(x["count"] for x in dist if x["success"] >= a["joint"])
    assert records("scale_exchange_gate") == [
        {
            "observed": a["joint"],
            "mean_million": round(1e6 * (mean / n)),
            "lo": min(r["success"] for r in dist),
            "hi": max(r["success"] for r in dist),
            "tail_million": round(1e6 * (tail / n)),
            "visual": int((a["joint"] - 3) * n >= mean and 20 * tail <= n),
            **{k: int(2 * a[k] >= a["miss"]) for k in ("pool", "ease", "gather")},
        }
    ]
