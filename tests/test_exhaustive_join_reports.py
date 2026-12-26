"""Disjoint outcomes from the two unlimited searches."""

import csv
from pathlib import Path


def read(name):
    with (Path(__file__).resolve().parents[1] / "reports" / (name + ".csv")).open(
        encoding="ascii"
    ) as f:
        return [
            {
                k: v
                if k in ("group", "metric", "arm", "control", "bank", "family", "mode")
                else int(v)
                for k, v in r.items()
            }
            for r in csv.DictReader(f)
        ]


def test_exhaustive_tables():
    scores = {
        (r["group"], r["arm"]): r for r in read("block_scores") if r["budget"] == 64
    }
    original = {(r["group"], r["metric"]): r for r in read("remainder_counts")}
    after = {(r["group"], r["metric"]): r for r in read("exhaustive_hits")}
    assert len(after) == 4
    for (g, k), r in after.items():
        z = original[g, k]
        assert (
            r["n"] == z["n"] == sum(r[m] for m in ("both", "serial", "two", "neither"))
        )
        assert r["both"] >= z["first"]
        for mode in ("serial", "two"):
            assert scores[g, mode][k] == r[mode + "_64"] <= r["both"] + r[mode]
        assert r["both"] + r["two"] == z["recovered"]
        assert r["blocked_serial"] <= min(z["blocked"], r["serial"])
    assert read("exhaustive_gate") == [
        {"interface": int(after["novel", "sewn"]["blocked_serial"] >= 3)}
    ]
