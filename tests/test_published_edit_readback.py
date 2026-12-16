"""Cross-check aggregate edit comparisons against each other and the earlier publication."""

import csv
from pathlib import Path

ARMS = {"stored", "repeat", "read", "visible", "default"}


def load(name):
    p = Path(__file__).parents[1] / "reports" / (name + ".csv")
    with p.open(newline="", encoding="ascii") as f:
        return [
            {k: int(v) if v.removeprefix("-").isdigit() else v for k, v in row.items()}
            for row in csv.DictReader(f)
        ]


def test_frozen_directions_and_denominators():
    ref = {r["support"]: r for r in load("bundles_audit_edit_counts")}
    counts = load("edit_readback_counts")
    assert len(counts) == len(ref) * len(ARMS)
    for r in counts:
        assert r["method"] in ARMS and all(
            r[k] == v for k, v in ref[r["support"]].items()
        )
        assert r["eligible"] == r["n"] - r["absent"] - r["invalid"] - r["rejected"]
        assert 0 <= r["cut_fail"] <= r["eligible"] - r["failed"]
    rows = load("edit_readback_scores")
    scores = {(r["support"], r["metric"], r["method"]): r for r in rows}
    assert len(rows) == len(scores)
    for (tag, subset, m), r in scores.items():
        assert r["n"] == ref[tag]["n"]
        assert 0 <= r["full"] <= r["hit"] <= r["same"] <= r["stable"] - r["failed"]
        assert r["stable"] <= r["selected"] <= r["n"]
        if subset == "coverage":
            s = scores[tag, "stable", m]
            assert all(
                r[k] == s[k]
                for k in (
                    "hit",
                    "same",
                    "stable",
                    "harmed",
                    "full",
                    "failed",
                    "cut_fail",
                )
            )
            assert r["selected"] == r["n"]
    pairs = load("edit_readback_pairs")
    assert len(pairs) == len(rows)
    for p in pairs:
        a, b = [
            scores[p["support"], p["metric"], k] for k in (p["method"], p["control"])
        ]
        assert p["selected"] == a["selected"] == b["selected"]
        assert p["gain"] - p["loss"] == a["hit"] - b["hit"]
        assert p["delta_ppm"] == round((a["hit"] - b["hit"]) * 1e6 / p["selected"])
        assert p["gain"] + p["loss"] <= p["stable"]
    old = load("bundles_audit_edit_scores")
    for r in old:
        for name, arm in (("repeat", "repeat"), ("edit", "stored")):
            s = scores[r["support"], r["method"], arm]
            assert all(
                s[f] == r[name + "_" + f]
                for f in ("hit", "same", "full", "failed", "harmed")
            )
            assert s["selected"] == r["selected"]
        (p,) = [
            v
            for v in pairs
            if (v["support"], v["metric"], v["method"], v["control"])
            == (r["support"], r["method"], "stored", "repeat")
        ]
        assert all(r[k] == p[k] for k in ("gain", "loss", "lo_ppm", "hi_ppm"))


def test_parent_groups_are_disjoint_and_recover_stable_comparison():
    parent = load("edit_readback_parents")
    stable = [
        r
        for r in load("edit_readback_scores")
        if r["support"] == "all" and r["metric"] == "stable"
    ]
    assert {r["method"] for r in stable} == ARMS
    for r in stable:
        g = [p for p in parent if p["method"] == r["method"]]
        assert len(g) == 4 and {(p["before"], p["correct"]): p["n"] for p in g} == {
            (1, 1): 48,
            (1, 0): 2,
            (0, 1): 10,
            (0, 0): 74,
        }
        assert sum(p["changed"] for p in g) == r["selected"] - r["same"] - r["failed"]
        for k in ("hit", "full", "failed"):
            assert sum(p[k] for p in g) == r[k]
        assert sum(p["stored_only"] - p["other_only"] for p in g) == 51 - r["hit"]
