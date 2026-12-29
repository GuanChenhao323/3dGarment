"""Reconcile perturbation counts with the independent reader bound."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "reports"


def read(name):
    with (ROOT / (name + ".csv")).open(encoding="ascii") as f:
        return [
            {k: v if k in ("group", "method") else int(v) for k, v in r.items()}
            for r in csv.DictReader(f)
        ]


def test_shared_amount_counts():
    c = {r["group"]: r for r in read("gather_sharing_counts")}
    n = {r["group"]: r for r in read("native_response_counts")}
    t = {(r["group"], r["method"]): r for r in read("gather_sharing_groups")}
    assert len(c) == 3 and len(t) == 12
    assert c["all"]["multiple"] == c["linked"]["n"]
    for key, row in c.items():
        r = t[key, "response"]
        b = t[key, "bundle"]
        assert r["n"] == row["n"] == b["n"]
        assert row["advance"] <= min(row["complete"], row["fewer"], row["shared"])
        assert row["shared"] <= row["joint"] <= min(r["pass"], row["fresh"]) <= row["n"]
        assert row["random_hits"] <= row["random_trials"] == 200 * row["n"]
        assert row["cross_bundle"] <= r["groups"] and row["cross_call"] <= r["groups"]
        assert row["minimum_sum"] <= row["seams"]
        for method in ("single", "response", "call", "bundle"):
            a = t[key, method]
            assert (
                a["pass"] <= row["n"]
                and a["pass"] <= a["feasible"] <= a["groups"] <= row["seams"]
            )
            assert t[key, "single"]["pass"] <= a["pass"]
        if key in n:
            assert (
                b["groups"] == n[key]["bundles"]
                and t[key, "call"]["groups"] == n[key]["calls"]
            )
            assert (
                row["respond"] <= n[key]["respond"] <= row["seams"] == n[key]["seams"]
            )
            assert row["edits"] == 2 * n[key]["stable"]
    [g] = read("gather_sharing_gate")
    [prev] = read("native_response_gate")
    assert prev["advance"] == 1 and prev["n"] == g["n"] == c["multiple"]["n"]
    assert g["eligible"] == c["multiple"]["advance"]
    assert g["advance"] == (2 * g["eligible"] >= g["n"] > 0)
