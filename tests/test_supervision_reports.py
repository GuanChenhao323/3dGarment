"""Validate structural supervision controls against the height study."""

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
                    "method",
                    "support",
                )
                else int(v)
                for k, v in r.items()
            }
            for r in csv.DictReader(f)
        ]


def test_scores():
    scores = read("supervision_scores")
    assert len(scores) == 12
    past = {r["group"]: r for r in read("height_scores") if r["arm"] == "height"}
    for r in scores:
        g = r["group"]
        assert r["n"] == past[g]["n"] == r["valid"] + r["failed"]
        assert r["n"] == r["missing"] + r["wrong"] + r["named"]
        assert 0 <= r["named"] <= r["complete"] <= r["valid"]
        assert r["mode_named"] <= r["complete"]
        assert r["hits"] <= r["match"] <= min(r["pred"], r["target"])
        assert r["target"] == past[g]["target"]
        assert (
            0
            <= r["exact"]
            <= r["oriented"]
            <= r["incidence"]
            <= r["both"]
            <= min(r["stitches"], r["panels"])
        )
        if r["arm"] == "height":
            assert r == past[g]
        if r["arm"] in ("direct", "marginal"):
            assert r["named"] == r["mode_named"] and r["hits"] == r["mode_hits"]


def test_matched_decisions():
    scores = {(r["group"], r["arm"]): r for r in read("supervision_scores")}
    pairs = read("supervision_pairs")
    assert len(pairs) == 54
    for r in pairs:
        g, m, k = r["group"], r["metric"], r["control"]
        a, b = scores[g, "height"], scores[g, k]
        d = r["gain"] - r["loss"]
        assert d == a[m] - b[m] and r["delta"] == round(d * 1e6 / a["n"])
        assert 1 < r["groups"] <= a["n"] and r["lo"] <= r["hi"]
    h = scores["all", "height"]["oriented"]
    (p,) = [
        r
        for r in pairs
        if (r["group"], r["control"], r["metric"]) == ("all", "marginal", "oriented")
    ]
    flags = {
        "marginal": int(h > scores["all", "marginal"]["oriented"]),
        "shuffled": int(h > scores["all", "shuffled"]["oriented"]),
        "interval": int(p["lo"] > 0),
    }
    assert read("supervision_gate") == [{**flags, "benefit": int(all(flags.values()))}]
