"""Reconcile fixed-coordinate scores with archived drawings and reader predictions."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "reports"


def read(name):
    with (ROOT / (name + ".csv")).open(encoding="ascii") as f:
        return [
            {
                k: v
                if k
                in (
                    "group",
                    "layout",
                    "reader",
                    "contrast",
                    "policy",
                    "arm",
                    "control",
                    "metric",
                )
                else int(v)
                for k, v in r.items()
            }
            for r in csv.DictReader(f)
        ]


def test_fixed_lookup_drawings():
    src = {
        (r["group"], r["arm"], r["policy"]): r
        for r in read("supervision_drawing_scores")
    }
    rows = read("cross_attach_scores")
    assert len(rows) == 18
    t = {(r["group"], r["layout"], r["reader"]): r for r in rows}
    assert len(t) == 18
    for (group, arm, k), r in t.items():
        b = src[group, arm, "mode"]
        for col in (
            "n",
            "verified",
            "complete",
            "solver_failed",
            "generation_rejected",
            "relation_rejected",
        ):
            assert r[col] == b[col]
        assert r["hits"] == r["plain_hits"] + r["gather_hits"] + r["ease_hits"]
        assert r["joint"] <= min(r["verified"], r["full_rule"], r["self_pass"])
        assert r["full_rule"] <= r["complete"] and r["changed"] <= min(
            r["n"], r["edits"]
        )
        if k == "mode":
            assert not r["edits"] and not r["changed"]
            for col in (
                "joint",
                "full_rule",
                "self_pass",
                "hits",
                "plain_hits",
                "gather_hits",
                "ease_hits",
            ):
                assert r[col] == b[col]
        if arm == "height" and k == "image":
            for col in ("full_rule", "hits", "plain_hits", "gather_hits", "ease_hits"):
                assert r[col] == src[group, arm, "predicted"][col]
    pairs = read("cross_attach_pairs")
    assert (
        len(pairs)
        == len({(r["group"], r["layout"], r["reader"], r["metric"]) for r in pairs})
        == 36
    )
    for r in pairs:
        group, arm, k, col = (r[h] for h in ("group", "layout", "reader", "metric"))
        assert k in ("mode", "shift")
        a, b = t[group, arm, "image"], t[group, arm, k]
        assert a[col] - b[col] == r["gain"] - r["loss"]
        assert r["delta"] == round(1e6 * (a[col] - b[col]) / r["n"])
        assert r["lo"] <= r["hi"] and 1 < r["clusters"] <= r["n"]
        if col != "hits":
            assert r["gain"] + r["loss"] <= r["n"]
