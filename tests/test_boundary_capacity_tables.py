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
            {k: int(v) if v.isdigit() else v for k, v in r.items()}
            for r in csv.DictReader(f)
        ]


def test_capacity_and_count_audits_agree():
    pool = {r["group"]: r for r in records("stitch_range") if r["arm"] == "pool"}
    measures = records("boundary_capacity")
    assert len(measures) == len({(r["group"], r["part"]) for r in measures}) == 8
    for r in measures:
        parent = pool[r["group"]]
        assert (
            r["n"]
            >= r["roster"]
            >= r["total"]
            >= r["per_panel"]
            >= r["exact_sizes"]
            >= 0
        )
        assert r["per_panel"] + r["one"] + r["two_plus"] == r["roster"]
        assert r["extra"] >= r["one"] + 2 * r["two_plus"]
        assert r["add_bound"] <= r["per_panel"]
        if r["part"] == "miss":
            assert r["roster"] == parent["roster"]
            assert r["n"] == parent["n"] - parent["hit"]
            assert r["add_bound"] <= parent["can_add"]
        else:
            assert r["n"] == parent["n"]
