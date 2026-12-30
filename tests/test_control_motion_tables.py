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


def test_motion_trials_and_anchors():
    rows = records("control_motion_scores")
    t = {(r["group"], r["arm"], r["method"]): r for r in rows}
    assert len(t) == len(rows) == 36
    old = {(r["group"], r["arm"]): r for r in records("boundary_geometry_scores")}
    for (g, a, m), r in t.items():
        b = t[g, a, "archive"]
        assert b["full_rule"] == r["full_rule"] and b["complete"] == r["complete"]
        assert r["self_pass"] >= b["self_pass"] and r["t1_fail"] <= b["t1_fail"]
        assert r["joint"] <= r["verified"] <= r["strict"] <= r["t2"]
        assert r["joint"] <= min(r["self_pass"], r["full_rule"])
        if m == "archive" and g != "focus":
            orig = old[g, "joint_" + a]
            assert all(r[k] == orig[k] for k in orig.keys() & r.keys() - {"arm"})
    states = records("control_motion_trials")
    assert len(states) == 24
    for r in states:
        g, a, m = r["group"], r["arm"], r["method"]
        assert r["satisfied"] == t[g, a, "archive"]["self_pass"]
        assert r["accepted"] + r["satisfied"] == t[g, a, m]["self_pass"]
        assert r["n"] == sum(
            r[k]
            for k in (
                "satisfied",
                "blocked",
                "accepted",
                "linear",
                "unknown",
                "cut",
                "iterations",
                "degenerate",
            )
        )
        assert r["eligible_complete"] <= r["n"] - r["satisfied"] - r["blocked"]
    pairs = records("control_motion_pairs")
    assert len(pairs) == 156
    for r in pairs:
        g, m = r["group"], r["metric"]
        a, b = t[g, "aligned", "flexible"], t[g, r["arm"], r["method"]]
        if m in ("iou_ppm", "f1_ppm", "cd_um"):
            delta = (a[m + "_sum"] - b[m + "_sum"]) / a["n"]
            if m == "cd_um":
                delta *= 1e6
        else:
            delta = 1e6 * (a[m] - b[m]) / a["n"]
        assert abs(delta - r["delta"]) <= 1
        if m in ("joint", "t2", "full_rule", "verified", "self_pass", "t1_fail"):
            assert a[m] - b[m] == r["higher"] - r["lower"]
    (gate,) = records("control_motion_gate")
    a = t["all", "aligned", "flexible"]
    b = t["all", "aligned", "archive"]
    assert gate["five"] == int(a["joint"] >= b["joint"] + 5)
    assert gate["similarity"] == int(
        a["joint"] > t["all", "aligned", "similarity"]["joint"]
    )
    assert gate["adopt"] == int(
        all(gate[k] for k in ("five", "similarity", "cut", "novel", "iou", "f1"))
    )
    assert gate["initial"] == int(gate["eligible"] < 5)
