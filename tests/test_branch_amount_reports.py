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


def test_interval_hierarchy():
    prev = {
        (r["group"], r["mode"], r["arm"]): r for r in read("branch_supervision_scores")
    }
    t = {
        (r["group"], r["mode"], r["arm"], r["policy"]): r
        for r in read("branch_amount_scores")
    }
    assert len(t) == 48
    for key, a in prev.items():
        v = t[key + ("selected",)]
        z = t[key + ("any",)]
        for r in (v, z):
            assert (
                r["median"]
                <= r["shared"]
                <= r["separate"]
                <= r["legal"]
                <= r["direction"]
                <= r["kind"]
                <= r["signed"]
                <= r["n"]
            )
        for k, name in (
            ("signed", "oriented"),
            ("kind", "kind"),
            ("direction", "direction"),
            ("median", "full"),
        ):
            assert v[k] == a[name]
        for k in (
            "signed",
            "kind",
            "direction",
            "legal",
            "separate",
            "shared",
            "median",
        ):
            assert z[k] >= v[k]
            if key[1] == "fixed":
                assert z[k] == t[key[0], "own", "height", "any"][k]


def test_reach_changes():
    rows = read("branch_amount_pairs")
    scores = {
        (r["group"], r["mode"], r["arm"]): r
        for r in read("branch_amount_scores")
        if r["policy"] == "selected"
    }
    assert len(rows) == 36
    for r in rows:
        g, m, k = r["group"], r["mode"], r["metric"]
        assert (
            r["gain"] - r["loss"]
            == scores[g, m, "global"][k] - scores[g, m, r["control"]][k]
        )
    changes = read("branch_amount_transitions")
    assert len(changes) == 12
    for v in changes:
        a = scores[v["group"], v["mode"], "global"]
        b = scores[v["group"], v["mode"], v["control"]]
        assert (
            v["new_median"]
            <= v["new_shared"]
            <= v["new_legal"]
            <= v["new"]
            == a["direction"] - v["held"]
        )
        assert (
            v["lost_median"]
            <= v["lost_shared"]
            <= v["lost"]
            == b["direction"] - v["held"]
        )
        assert (
            v["new_median"] - v["lost_median"] + v["held_gain"] - v["held_loss"]
            == a["median"] - b["median"]
        )
    [gate] = read("branch_amount_gate")
    [z] = [
        v
        for v in changes
        if (v["group"], v["mode"], v["control"]) == ("all", "own", "height")
    ]
    assert gate["reachable"] == (z["new"] > 0 and 2 * z["new_shared"] >= z["new"])
    for mode in ("own", "fixed"):
        assert gate[mode] == all(
            scores["all", mode, "global"]["shared"]
            >= scores["all", mode, c]["shared"] + 5
            for c in ("height", "permuted")
        )
    assert gate["advance"] == all(gate[k] for k in ("reachable", "own", "fixed"))
