"""Check that every structural hit is consistent with the legal-replacement diagnosis."""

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


def test_partition():
    published = {(r["group"], r["arm"], r["budget"]): r for r in read("block_scores")}
    t = {(r["group"], r["metric"]): r for r in read("remainder_counts")}
    assert len(t) == 4
    counts = (
        "first",
        "no_host",
        "no_cut",
        "remainder",
        "donor",
        "limit",
        "listed",
        "more",
    )
    for (g, m), r in t.items():
        s = published[g, "two", 64]
        assert r["n"] == s["n"] == sum(r[f] for f in counts)
        assert r["first"] == s[m] - s["new_" + m]
        assert r["listed"] == s["new_" + m]
        assert r["blocked"] == r["no_host"] + r["no_cut"] + r["remainder"]
        assert r["possible"] == r["n"] - r["blocked"]
        assert s[m] <= r["recovered"] == s[m] + r["more"] <= r["possible"]
        assert r["possible"] - r["recovered"] == r["donor"] + r["limit"]
        assert r["recovered"] <= t[g, "sewn"]["recovered"]
        assert r["possible"] <= t[g, "sewn"]["possible"]
    a = t["novel", "sewn"]
    host = int(2 * a["blocked"] >= a["n"] - a["first"])
    search = int(not host and a["more"] >= 3)
    assert read("remainder_gate") == [
        {"host": host, "search": search, "donor": 1 - host - search}
    ]
