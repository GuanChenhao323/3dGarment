import csv
from pathlib import Path


def test_complete_targets_and_limits():
    with Path("reports/packed_query_capacity.csv").open(encoding="utf8") as f:
        rows = {
            x.pop("group"): {k: int(v) for k, v in x.items()} for x in csv.DictReader(f)
        }
    assert list(rows) == ["train", "all", "unseen", "novel"]
    for row, n in zip(rows.values(), (10000, 500, 111, 42), strict=True):
        assert row["n"] == row["roundtrip"] == row["pool322"] == n
        assert row["max_sewn"] <= row["max_edges"] <= 322
        assert row["max_edges"] < row["max_actions"] <= 320
        assert row["grid56"] <= row["pool56"] == row["sewn56"] <= n
        assert row["grid56"] <= row["grid"] <= min(row["panel23"], row["width14"])
        assert row["grid"] >= row["panel23"] + row["width14"] - n
        assert row["grid56"] >= row["grid"] + row["sewn56"] - n
    assert [(r["grid"], r["grid56"]) for r in rows.values()] == [
        (7243, 3746),
        (366, 193),
        (74, 15),
        (22, 0),
    ]
    assert rows["novel"]["pool56"] == 0
