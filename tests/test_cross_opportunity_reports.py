"""Check coverage by correspondence and exact selector upper bounds."""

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
                    "map",
                    "kind",
                    "arm",
                    "control",
                    "metric",
                )
                else int(v)
                for k, v in r.items()
            }
            for r in csv.DictReader(f)
        ]


def test_opportunity_counts():
    x = read("cross_opportunity_counts")
    a = {(r["group"], r["layout"], r["reader"]): r for r in read("cross_attach_scores")}
    b = {
        (r["group"], r["layout"], r["metric"]): r
        for r in read("cross_opportunity_bounds")
    }
    d = {
        (r["group"], r["layout"], r["map"]): r
        for r in read("cross_opportunity_effects")
    }
    prior = {
        (r["group"], r["arm"]): r
        for r in read("supervision_drawing_scores")
        if r["policy"] == "mode"
    }
    assert len(x) == 48 and len(a) == 18 and len(b) == 12 and len(d) == 18
    for r in x:
        assert (
            r["both"] + r["gain"] + r["loss"] + r["role"] + r["amount"]
            == r["matched"]
            <= r["target"]
        )
        assert r["cases"] == (
            prior[r["group"], r["layout"]]["complete"]
            if r["map"] == "complete"
            else r["n"] - prior[r["group"], r["layout"]]["complete"]
        )
        if r["map"] == "complete":
            assert r["matched"] == r["target"]
        if r["kind"] == "seam_equal":
            assert r["amount"] == 0
    for (g, h), base in prior.items():
        if h not in ("height", "marginal"):
            continue
        z = [r for r in x if r["group"] == g and r["layout"] == h]
        assert len(z) == 8 and sum(r["matched"] for r in z) == base["matched"]
        assert sum(r["both"] + r["loss"] for r in z) == a[g, h, "mode"]["hits"]
        assert sum(r["both"] + r["gain"] for r in z) == a[g, h, "image"]["hits"]
        for flag in ("partial", "complete", "all"):
            u = d[g, h, flag]
            assert (
                sum(r["gain"] - r["loss"] for r in z if flag in ("all", r["map"]))
                == u["net"]
            )
            assert u["delta"] == round(1e6 * u["net"] / u["n"])
        c, j = b[g, h, "command"], b[g, h, "joint"]
        for k in ("mode", "image", "whole", "pair", "edge"):
            assert j[k] <= c[k]
        for k in ("mode", "image"):
            assert c[k] == a[g, h, k]["full_rule"] and j[k] == a[g, h, k]["joint"]
        for t in (c, j):
            assert (
                max(t["mode"], t["image"])
                <= t["whole"]
                <= t["pair"]
                <= t["edge"]
                <= t["complete"]
            )
        assert c["edge"] + c["role"] + c["amount"] + c["mixed"] == base["complete"]
        assert j["edge"] <= base["verified"]
    gate = read("cross_opportunity_gate")
    for r in gate:
        for k, g, f in (
            ("added", "all", "command"),
            ("static", "all", "joint"),
            ("unseen", "unseen", "command"),
        ):
            v = b[g, r["layout"], f]
            assert r[k] == v["pair"] - max(v["mode"], v["image"])
        assert r["advance"] == all(
            z["added"] >= 10 and z["static"] >= 5 and z["unseen"] > 0 for z in gate
        )
