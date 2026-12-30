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


def test_fallback():
    t = {(r["group"], r["arm"]): r for r in records("early_cut_scores")}
    old = {(r["group"], r["arm"]): r for r in records("early_gather_scores")}
    assert len(t) == 10
    for k, r in t.items():
        a = old[k]
        assert a["n"] == r["n"]
        assert r["t1_fail"] == a["t1_fail"] + r["new_cut"] - r["saved_cut"]
        assert r["new_cut"] + r["saved_cut"] <= r["switched"] <= r["n"]
        assert 0 <= r["both_bad"] <= r["switched"]
        assert r["joint"] <= min(r["verified"], r["self_pass"], r["full_rule"])
        assert r["fixed"] <= min(r["n"] - r["t1_fail"], r["self_pass"])
    for r in records("early_cut_failures"):
        k = r["arm"]
        assert r["n"] == 23 - old["changed", k]["joint"]
        assert all(0 <= v <= r["n"] for a, v in r.items() if a != "arm")
    a, b = t["changed", "cc"], t["changed", "ac"]
    gate = {
        "joint": int(a["joint"] - b["joint"] >= 5),
        "fixed": int(a["fixed"] - b["fixed"] >= 5),
        "cut": int(a["t1_fail"] <= b["t1_fail"]),
    }
    assert records("early_cut_gate") == [{**gate, "edit": int(all(gate.values()))}]
