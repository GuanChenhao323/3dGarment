"""Check rank support, calibration order and the prospective decision."""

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
                    "priority",
                    "kind",
                    "reader",
                    "map",
                )
                else int(v)
                for k, v in r.items()
            }
            for r in csv.DictReader(f)
        ]


def test_ceiling_and_support():
    arms = read("amount_order_bounds")
    assert len(arms) == 2
    for r in arms:
        prior = next(
            a
            for a in read("paired_role_scores")
            if a["group"] == "separated" and a["arm"] == r["reader"]
        )
        assert (prior["n"], prior["sides"], prior["amounts"]) == (
            r["n"],
            r["directed"],
            r["predicted"],
        )
        assert (
            r["predicted"]
            <= r["shared"]
            <= r["private"]
            <= r["ties_only"]
            <= r["directed"]
            <= r["n"]
        )
    between, within = read("amount_order_pairs")
    assert (between["mode"], within["mode"]) == ("between", "within")
    for r in (between, within):
        assert 0 < r["plans"] <= r["images"] <= 301
        assert r["units"] <= r["win"] + r["tie"] + r["loss"] <= r["common"]
        assert 0 <= r["lo"] <= r["score"] <= r["hi"] <= 1000000
    assert within["units"] == within["images"]
    rank = between["plans"] >= 10 and between["lo"] > 500000
    gain = all(r["shared"] - r["predicted"] >= 5 for r in arms)
    a = arms[0]
    internal = 2 * (a["directed"] - a["private"]) > a["directed"] - a["predicted"]
    assert read("amount_order_gate") == [
        {
            "rank": int(rank),
            "gain": int(gain),
            "calibrate": int(rank and gain),
            "internal": int(internal),
        }
    ]
    assert not (rank and gain) and not internal
