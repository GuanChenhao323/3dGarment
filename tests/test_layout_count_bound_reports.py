"""Recover the layout-only bounds and per-layout differences from aggregate bins."""

import csv
from pathlib import Path


def read(name):
    with (Path(__file__).resolve().parents[1] / "reports" / (name + ".csv")).open(
        encoding="ascii"
    ) as f:
        return list(csv.DictReader(f))


def test_count_ceiling():
    ceilings = {
        r["group"]: int(r["constant"])
        for r in read("plan_exchange_counts")
        if r["metric"] == "count"
    }
    ceilings["singleton"] = ceilings["all"] - ceilings["repeat"]
    scores = {(r["group"], r["arm"]): r for r in read("paired_role_scores")}
    hist = read("layout_bound_bins")
    totals = read("layout_bound_counts")
    assert len(totals) == len({(r["group"], r["arm"]) for r in totals}) == 12
    for row in totals:
        g, k = row["group"], row["arm"]
        z = {key: int(v) for key, v in row.items() if key not in ("group", "arm")}
        assert z["hits"] == int(scores[g, k]["sides"])
        assert z["n"] == int(scores[g, k]["n"])
        assert z["bound"] == ceilings[g]
        counts = [
            int(b["net"])
            for b in hist
            if (b["group"], b["arm"]) == (g, k)
            for _ in range(int(b["streams"]))
        ]
        assert len(counts) == z["streams"] == z["positive"] + z["negative"] + z["tie"]
        assert z["tie"] == counts.count(0) and z["positive"] == sum(
            x > 0 for x in counts
        )
        assert z["gain"] == sum(max(0, x) for x in counts)
        assert (
            z["net"] == sum(counts) == z["hits"] - z["bound"] == z["gain"] - z["loss"]
        )
        assert z["max"] == max(counts)
        assert z["min_without_one"] == min(sum(counts) - x for x in counts)
        assert abs(1e6 * z["net"] / z["n"] - z["delta_ppm"]) <= 0.5001
        assert z["lo"] <= z["hi"]
        if g == "singleton":
            assert z["positive"] == 0 and z["gain"] == 0
