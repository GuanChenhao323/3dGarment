"""Check the score sweep endpoints and feasible maxima."""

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
                    "support",
                    "mode",
                    "bank",
                    "metric",
                    "against",
                    "arm",
                    "control",
                    "policy",
                    "other",
                    "base",
                    "reader",
                )
                else int(v)
                for k, v in r.items()
            }
            for r in csv.DictReader(f)
        ]


def test_endpoints_and_limits():
    inputs = {
        v["policy"]: v
        for v in read("contact_count_scores")
        if v["group"] == "all" and v["bank"] == "distinct"
    }
    out = read("count_score_bound")
    assert len(out) == len({(r["base"], r["reader"]) for r in out}) == 4
    for r in out:
        base = r["base"] if r["base"] != "planner" else "first"
        assert r["n"] == 500 and r["points"] >= 2 and r["clamped"] == 0
        assert (r["start"], r["end"]) == (
            inputs[base]["sewn"],
            inputs[r["reader"]]["sewn"],
        )
        assert max(r["start"], r["end"]) <= r["best"] <= r["independent"] <= 366
        assert -1 <= r["safe"] <= r["best"]
        assert (r["unsupported"] == -1) == (r["best"] < 311)
        assert r["safe"] < 311 or 1 <= r["unsupported"] <= 11
        assert r["advance"] == int(r["safe"] >= 316)
