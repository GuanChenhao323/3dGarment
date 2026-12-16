"""Consistency checks between predicted seams, pinned labels and conflicts."""

import csv
from pathlib import Path


def read(tag):
    path = (
        Path(__file__).resolve().parents[1]
        / "reports"
        / ("simultaneous_" + tag + ".csv")
    )
    with path.open(encoding="ascii", newline="") as f:
        return [
            {k: int(x) if x.isdigit() else x for k, x in r.items()}
            for r in csv.DictReader(f)
        ]


def test_all_attempts():
    values = {
        (r["support"], r["method"], r["metric"]): r for r in read("pinned_scores")
    }
    assert len(values) == 32
    for (support, method, stage), r in values.items():
        n, bad, req, ref = {
            "all": (500, 15, 13078, 8983),
            "unseen": (111, 11, 3853, 2156),
        }[support]
        assert r["valid"] + r["rejected"] == r["n"] == n
        assert r["rejected"] == bad and r["requests"] == req
        assert (
            r["pinned"]
            == ref
            == sum(r[k] for k in ("own_only", "ref_only", "both_pass", "both_fail"))
        )
        assert r["ref_over"] == r["own_only"] + r["both_fail"]
        assert r["own_over"] >= r["ref_only"] + r["both_fail"]
        if method.startswith("joint_"):
            assert r["own_pass"] == r["valid"] and r["own_over"] == 0
    changes = read("pinned_changes")
    assert len(changes) == 32
    for r in changes:
        stage, what = r["metric"].split("_")
        f = what + "_over"
        before = values[r["support"], r["control"], stage]
        after = values[r["support"], r["method"], stage]
        assert (
            r["paired"]
            == before["valid"]
            == after["valid"]
            == r["better"] + r["worse"] + r["same"]
        )
        assert r["seams"] == before["requests" if what == "own" else "pinned"]
        assert before[f] - after[f] == r["fix"] - r["harm"]


def test_relative_seam_conflicts():
    tallies = read("conflict_scores")
    parts = read("conflict_types")
    assert len(tallies) == 12 and len(parts) == 60
    refs = {
        (x["support"], x["method"]): x
        for x in read("pinned_scores")
        if x["metric"] == "final"
    }
    for r in tallies:
        group = [
            x
            for x in parts
            if x["method"] == r["method"] and x["support"] == r["support"]
        ]
        assert {x["metric"] for x in group} == {
            "missed",
            "direction",
            "extra",
            "amount",
            "other",
        }
        for f in ("errors", "over_0", "over_10", "over_25", "over_50"):
            assert r[f] == sum(x[f] for x in group)
        for x in [r, *group]:
            assert (
                0
                <= x["over_50"]
                <= x["over_25"]
                <= x["over_10"]
                <= x["over_0"]
                <= x["errors"]
                <= x["pinned"]
            )
        assert r["severe"] <= r["affected"] <= r["n"]
        if r["support"] != "complete":
            old = refs[r["support"], "joint_" + r["method"]]
            assert old["ref_over"] == r["errors"] and old["pinned"] == r["pinned"]
