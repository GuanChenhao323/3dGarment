"""Reconcile count summaries with separately graded development outcomes."""

import csv
from pathlib import Path

REPORTS = Path(__file__).resolve().parents[1] / "reports"


def read(name, *keys):
    out = {}
    with (REPORTS / (name + ".csv")).open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            key = tuple(row.pop(k) for k in keys)
            assert key not in out
            out[key] = {k: int(v) for k, v in row.items()}
    assert out
    return out


def test_design_partitions():
    for name, extra in [
        ("cues_summary", ()),
        ("cues_probes", ("method",)),
        ("known_sets", ("method",)),
        ("known_union", ()),
        ("collision_misses", ()),
    ]:
        data = read(name, "support", *extra)
        for (group, *tail), row in data.items():
            if group in ("all", "all_text"):
                suffix = group[3:]
                pieces = [
                    data[(s + suffix, *tail)] for s in ("familiar", "boundary", "novel")
                ]
                for field, count in row.items():
                    assert count == sum(p[field] for p in pieces), (name, group, field)


def test_nominations():
    support = read("cues_summary", "support")
    for (group, _), r in read("cues_probes", "support", "method").items():
        s = support[group,]
        assert r["correct"] + r["wrong"] + r["abstain"] == s["n"] == r["n"]
        assert 0 <= r["correct"] <= r["hits"] <= s["values"] <= 32 * s["absent"]
        assert 0 <= r["all_hits"] - r["hits"] <= 32 * s["n"] - s["values"]


def test_oracle_changes():
    sets = read("known_sets", "support", "method")
    union = read("known_union", "support")
    misses = read("collision_misses", "support")
    for (group, method), r in sets.items():
        s = union[group,]
        assert r["valid"] == r["n"] == s["n"]
        assert r["exact"] <= r["oriented"] <= r["incidence"]
        assert s["original"] + r["gain"] - r["loss"] == r["incidence"]
        assert s["original"] + s["one_gain"] == s["one"]
        if method == "all":
            m = misses[group,]
            assert r["incidence"] + m["misses"] == m["n"] == r["n"]
            assert m["strict"] <= m["supported"] <= m["misses"]
            assert s["one"] + s["all_only"] - s["single_only"] == r["incidence"]


def test_paired_and_minimum():
    pairs = read("pairedcounts_summary", "support")
    sets = read("known_sets", "support", "method")
    union = read("known_union", "support")
    for (group,), r in pairs.items():
        assert r["base"] == union[group,]["original"]
        assert r["one"] == union[group,]["one"]
        assert r["one"] + r["added"] == r["pair"]
        assert r["pair"] + r["all_only"] - r["pair_only"] == r["together"]
        assert r["together"] == sets[group, "all"]["incidence"]
        assert r["exact_together"] == sets[group, "all"]["exact"]
    sizes = read("minimum_sizes", "mode", "lower")
    for mode, limit in [("regional", 8), ("individual", 32)]:
        rows = [r for (m, _), r in sizes.items() if m == mode]
        assert sum(r["n"] for r in rows) == pairs["novel",]["all_only"]
        for (m, size), row in sizes.items():
            if m == mode:
                assert 1 <= int(size) <= limit
                assert row["exact"] <= row["graph"] <= row["certified"] <= row["n"]
                assert row["same"] <= row["graph"]
                assert row["n"] <= row["calls"] <= 64 * row["n"]
