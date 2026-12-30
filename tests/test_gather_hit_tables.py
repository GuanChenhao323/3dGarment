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


def test_staged_net_reproduces_both_previous_endpoints():
    stages = records("gather_hit_stages")
    scores = {
        s["arm"]: s for s in records("shared_interval_scores") if s["group"] == "all"
    }
    assert {s["stage"]: s["n"] for s in stages} == {
        "incomplete": 307,
        "roles": 40,
        "ease": 11,
        "gather": 43,
        "correct": 99,
    }
    assert (
        sum(s["gain"] - s["loss"] for s in stages)
        == scores["visual"]["gather_hits"] - scores["median"]["gather_hits"]
        == 76
    )
    for name, k in [("visual", "visual"), ("base", "median")]:
        assert sum(s[name] for s in stages) == scores[k]["full"]
    for s in stages:
        assert 0 <= s["mixed"] <= min(s["better"], s["worse"])
        assert s["better"] + s["worse"] - s["mixed"] <= s["n"]
        assert s["better"] <= s["gain"] and s["worse"] <= s["loss"]


def test_label_assisted_ceiling():
    rows = records("gather_hit_capacity")
    assert len(rows) == 5
    assert {r["method"]: (r["new"], r["lost"]) for r in rows} == {
        "whole": (2, 0),
        "group": (3, 0),
        "grid": (43, 0),
        "continuous": (43, 0),
        "shared": (18, 3),
    }
    for r in rows:
        assert r["n"] == 500 and r["possible"] == 99 + r["new"] - r["lost"]
