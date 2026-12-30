import csv
from pathlib import Path


def test_pool_partition():
    with (
        Path(__file__)
        .resolve()
        .parents[1]
        .joinpath("reports/stitch_range.csv")
        .open(encoding="utf8") as f
    ):
        rows = list(csv.DictReader(f))
    assert len(rows) == 16
    for g, n in (("all", 500), ("unseen", 111), ("novel", 42), ("missing", 26)):
        block = {
            r["arm"]: {k: int(v) for k, v in r.items() if k not in ("arm", "group")}
            for r in rows
            if r["group"] == g
        }
        assert set(block) == {"seven", "sum", "margin", "pool"}
        for r in block.values():
            misses = r["short"] + r["long"] + r["interior"]
            assert n == r["n"] == r["hit"] + misses
            assert misses == r["one"] + r["two"] + r["larger"]
            assert 0 <= r["can_add"] <= r["roster"] <= misses
            assert block["pool"]["hit"] >= r["hit"]
            assert block["pool"]["long"] <= r["long"]
            assert block["pool"]["short"] <= r["short"]
