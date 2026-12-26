"""Recheck matched geometry, prior controls and both decision intervals."""

import csv
from pathlib import Path


def read(name):
    with (Path(__file__).resolve().parents[1] / "reports" / (name + ".csv")).open(
        encoding="ascii"
    ) as f:
        return [
            {
                k: v
                if k
                in (
                    "group",
                    "metric",
                    "arm",
                    "control",
                    "bank",
                    "family",
                    "mode",
                    "support",
                    "method",
                )
                else int(v)
                for k, v in r.items()
            }
            for r in csv.DictReader(f)
        ]


def test_projection_controls():
    baseline = {(s["support"], s["method"]): s for s in read("typed_transfer_scores")}
    baseline.update(
        {
            (s["support"], "raw"): s
            for s in read("neutral_joint_scores")
            if s["method"] == "raw"
        }
    )
    data = read("execution_height_scores")
    assert len(data) == 27
    for r in data:
        n = r["n"]
        g, k = r["group"], r["arm"]
        assert n == {"all": 500, "unseen": 111, "novel": 42}[g]
        assert (
            sum(
                r[x]
                for x in (
                    "valid",
                    "generation_rejected",
                    "relation_rejected",
                    "solver_failed",
                )
            )
            == n
        )
        assert r["peak_um"] <= 10000
        assert (
            r["exact_joint"]
            <= r["joint"]
            <= min(r["verified"], r["full_rule"], r["self_pass"])
        )
        assert r["verified"] <= r["strict"] <= r["t2"]
        assert r["hits"] == r["plain_hits"] + r["ease_hits"] + r["gather_hits"]
        for x in ("iou", "f1"):
            assert r[x + "_ppm"] == round(r[x + "_sum"] / n)
        if g != "novel" and k in ("typed", "mode", "equal", "raw"):
            prior = baseline[g, k]
            for m in r.keys() & prior.keys():
                assert r[m] == prior[m]
    (reuse,) = read("execution_height_reuse")
    assert reuse["images"] == 500
    assert (
        0
        <= reuse["changed"]
        <= reuse["solves"]
        == reuse["graded"]
        <= 5 * reuse["changed"]
    )


def test_execution_gate():
    scores = {(r["group"], r["arm"]): r for r in read("execution_height_scores")}
    pairs = read("execution_height_pairs")
    assert len(pairs) == 3 * 8 * 13
    for r in pairs:
        g, k, m = r["group"], r["control"], r["metric"]
        a, b = scores[g, "height"], scores[g, k]
        d = (
            (a[m] - b[m]) * 10**6
            if not m.endswith("_ppm")
            else a[m[:-3] + "sum"] - b[m[:-3] + "sum"]
        )
        assert abs(r["delta"] - d / a["n"]) <= 0.501
        if m in (
            "joint",
            "verified",
            "t2",
            "strict",
            "full_rule",
            "t1_fail",
            "self_pass",
        ):
            assert r["higher"] - r["lower"] == a[m] - b[m]
    a, b = scores["all", "height"], scores["all", "mode"]
    (z,) = [
        r
        for r in pairs
        if (r["group"], r["metric"], r["control"]) == ("all", "joint", "mode")
    ]
    flags = {
        "joint": int(z["lo"] > 0 and z["graph_lo"] > 0),
        "controls": int(
            all(
                a["joint"] > scores["all", k]["joint"]
                for k in ("reverse", "mean", "shift", "regional")
            )
        ),
        "verified": int(a["verified"] >= b["verified"]),
        "cut": int(a["t1_fail"] <= b["t1_fail"]),
        "fidelity": int(min(a[k] - b[k] for k in ("iou_sum", "f1_sum")) >= -1000000),
    }
    assert read("execution_height_gate") == [
        {**flags, "replace": int(all(flags.values()))}
    ]
