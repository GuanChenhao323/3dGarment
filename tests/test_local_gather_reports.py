"""Reconcile perturbation counts with the independent reader bound."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "reports"


def read(name):
    with (ROOT / (name + ".csv")).open(encoding="ascii") as f:
        return [
            {
                k: v if k in ("group", "policy", "arm", "control", "metric") else int(v)
                for k, v in r.items()
            }
            for r in csv.DictReader(f)
        ]


def test_paired_voting():
    t = {(r["group"], r["policy"]): r for r in read("local_gather_scores")}
    assert len(t) == 24
    for r in read("branch_axis_scores"):
        if r["arm"] == "own" and r["policy"] == "median":
            m = t[r["group"], "median"]
            for k in ("n", "full", "hits", "named"):
                assert r[k] == m[k]
    for (group, arm), r in t.items():
        m = t[group, "median"]
        for k in ("n", "variable", "matched", "directed"):
            assert m[k] == r[k]
        assert 0 <= r["full"] <= r["directed"] <= r["n"]
        assert 0 <= r["correct"] <= r["matched"] <= r["variable"]
        assert r["hits"] - m["hits"] == r["correct"] - m["correct"]
        assert 0 <= r["changed"] <= r["variable"] and m["changed"] == 0
    z = read("local_gather_pairs")
    assert len(z) == 72
    for r in z:
        a = t[r["group"], r["arm"]]
        b = t[r["group"], r["control"]]
        k = r["metric"]
        assert r["gain"] - r["loss"] == a[k] - b[k]
        assert r["delta"] == round(1e6 * (a[k] - b[k]) / r["n"])
        assert 1 < r["clusters"] <= r["n"] and r["lo"] <= r["hi"]
        assert r["gain"] + r["loss"] <= (r["n"] if k == "full" else a["matched"])
    [g] = read("local_gather_gate")
    a, b = t["all", "local"], t["all", "median"]
    assert g["gain"] == (a["full"] >= b["full"] + 5)
    assert g["controls"] == (
        a["full"] > max(t["all", k]["full"] for k in ("prior", "shift"))
    )
    assert g["named_hits"] == (a["hits"] >= b["hits"])
    assert g["new"] == (t["new", "local"]["full"] > t["new", "median"]["full"])
    assert g["unseen"] == (
        t["unseen", "local"]["full"] >= t["unseen", "median"]["full"]
    )
    assert g["advance"] == all(v for k, v in g.items() if k != "advance")
