"""Reconcile all outcomes with Height and with target-level transitions."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "reports"


def read(name):
    with (ROOT / (name + ".csv")).open(encoding="ascii") as f:
        return [
            {
                k: v
                if k in ("arm", "group", "mode", "control", "metric", "policy", "truth")
                else int(v)
                for k, v in r.items()
            }
            for r in csv.DictReader(f)
        ]


def test_reader_counts():
    old = {
        (r["group"], r["policy"]): r
        for r in read("branch_axis_scores")
        if r["arm"] == "own"
    }
    table = {(r["group"], r["arm"]): r for r in read("reader_cover_counts")}
    assert len(table) == 12
    for (g, k), r in table.items():
        assert r["zero"] + r["one"] + r["two"] + r["more"] == r["directed"]
        assert r["errors"] >= r["one"] + 2 * r["two"] + 3 * r["more"]
        assert r["n"] == old[g, "median"]["n"]
        if k != "bundle":
            assert r["errors"] >= table[g, "bundle"]["errors"]
            assert r["zero"] <= table[g, "bundle"]["zero"]
        if k not in ("bundle", "single"):
            assert r["zero"] == old[g, k]["full"]
            assert r["zero"] <= table[g, "single"]["zero"]
            assert r["errors"] >= table[g, "single"]["errors"]
    for r in read("reader_cover_types"):
        assert sum(r[k] for k in ("gather", "ease", "both", "either")) == r["failed"]
        assert r["failed"] + table[r["group"], "bundle"]["zero"] == r["directed"]
    [gate] = read("reader_cover_gate")
    assert (
        gate["gain"] == table["new", "bundle"]["zero"] - table["new", "median"]["zero"]
    )
    assert gate["advance"] == (gate["gain"] >= 5)
