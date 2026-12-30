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


def test_tie_opportunities():
    rows = records("optimal_transfer_ties")
    expected = {
        r["arm"]: r["opportunity"]
        for r in records("simultaneous_transfer_scores")
        if r["group"] == "all" and r["scope"] == "sewn"
    }
    assert len(rows) == len(expected) == 5
    for r in rows:
        assert expected[r["arm"]] == r["n"] >= r["initial"] >= r["common"] >= r["edges"]
        assert r["added_um"] >= r["max_um"] >= 0
        assert r["initial"] == r["common"] == 3
        assert (
            r["edges"] == r["near"] == r["raw_suboptimal"] == r["final_suboptimal"] == 0
        )
    assert records("optimal_transfer_gate") == [{"next": "motion"}]
