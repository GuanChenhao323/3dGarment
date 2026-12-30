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


def test_relaxed_and_exact_cost_partition():
    rows = records("anonymous_gaps")
    original = {
        r["group"]: r for r in records("full_menu_scores") if r["arm"] == "count"
    }
    assert len(rows) == 3
    for r in rows:
        row = original[r["group"]]
        assert r["n"] == {"all": 116, "unseen": 59, "novel": 30}[r["group"]]
        assert r["correct"] == row["new"]
        assert r["resolved"] == sum(
            r[k] for k in ("correct", "counts", "partners", "ports", "tied")
        )
        assert r["n"] == r["resolved"] + r["unknown"] + r["impossible"] + r["failed"]
        assert 0 <= r["under_one"] <= r["resolved"]
        assert 0 <= r["median_micro"] <= r["gap_sum_micro"]
