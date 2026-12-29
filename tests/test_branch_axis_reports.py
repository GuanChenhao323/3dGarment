"""Reconcile all outcomes with Height and with target-level transitions."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "reports"


def read(name):
    with (ROOT / (name + ".csv")).open(encoding="ascii") as f:
        return [
            {
                k: v
                if k in ("arm", "group", "mode", "control", "metric", "policy", "truth")
                else int(v)
                for k, v in r.items()
            }
            for r in csv.DictReader(f)
        ]


def test_axis_replay():
    t = {(r["group"], r["arm"], r["policy"]): r for r in read("branch_axis_scores")}
    old = {
        (r["group"], r["mode"], r["arm"]): r for r in read("branch_supervision_scores")
    }
    cap = {
        (r["group"], r["mode"], r["arm"]): r
        for r in read("branch_amount_scores")
        if r["policy"] == "selected"
    }
    assert len(t) == 60
    for (g, m, k), r in t.items():
        if g != "new":
            key = (g, "own", "height") if m == "height" else (g, m, "global")
            assert r["full"] <= cap[key]["shared" if k != "full" else "separate"]
            if k == "median":
                assert all(r[j] == old[key][j] for j in ("n", "full", "hits", "named"))
        else:
            assert r["n"] == 32
    [z] = [
        r
        for r in read("branch_amount_transitions")
        if (r["group"], r["mode"], r["control"]) == ("all", "own", "height")
    ]
    assert t["new", "own", "median"]["full"] == z["new_median"]
    assert t["new", "own", "axis"]["full"] <= z["new_shared"]
    pairs = read("branch_axis_pairs")
    assert len(pairs) == 144
    for r in pairs:
        g, m, k, j = r["group"], r["arm"], r["policy"], r["metric"]
        assert r["gain"] - r["loss"] == t[g, m, "axis"][j] - t[g, m, k][j]


def test_transfer_criteria():
    t = {
        (r["group"], r["policy"]): r
        for r in read("branch_axis_scores")
        if r["arm"] == "own"
    }
    [z] = read("branch_axis_gate")
    x = t["all", "axis"]
    assert z["gain"] == (x["full"] >= t["all", "median"]["full"] + 5)
    assert z["controls"] == all(
        x["full"] > t["all", k]["full"] for k in ("mean", "shift")
    )
    assert z["named_hits"] == (x["hits"] >= t["all", "median"]["hits"])
    assert z["new"] == (t["new", "axis"]["full"] > t["new", "median"]["full"])
    assert z["unseen"] == (t["unseen", "axis"]["full"] >= t["unseen", "median"]["full"])
    assert z["advance"] == all(z[k] for k in z.keys() - {"advance"})
