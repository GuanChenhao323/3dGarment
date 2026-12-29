"""Reconcile perturbation counts with the independent reader bound."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "reports"


def read(name):
    with (ROOT / (name + ".csv")).open(encoding="ascii") as f:
        return [
            {k: v if k in ("group", "method") else int(v) for k, v in r.items()}
            for r in csv.DictReader(f)
        ]


def test_panel_constraints():
    t = {(v["group"], v["method"]): v for v in read("panel_gather_sharing")}
    assert len(t) == 20
    for (group, method), row in t.items():
        part, mode = method.split("_")
        pair = t[group, "pair_" + mode]
        assert (row["n"], row["directed"], row["baseline"]) == (
            (500, 221, 118) if group == "all" else (32, 32, 2)
        )
        assert row["full"] == row["baseline"] + row["gain"] - row["loss"]
        assert row["full"] <= min(row["gather"], row["ease_ok"])
        assert (
            row["gather"] + row["miss_conflict"] + row["collateral"] == row["directed"]
        )
        assert row["gather"] - row["active"] == row["directed"] - row["with_gather"]
        assert row["active"] + row["lost"] == pair["active"]
        assert row["merged"] <= row["with_gather"]
        assert row["bad"] <= row["groups"] <= pair["groups"] <= row["requests"]
        assert (
            t[group, part + "_absolute"]["groups"]
            == t[group, part + "_relative"]["groups"]
        )
        if part in ("donor", "receiver"):
            assert (
                t[group, "component_" + mode]["groups"]
                <= t[group, "small_" + mode]["groups"]
                <= row["groups"]
            )
    [g] = read("panel_gather_gate")
    a, b, c = (
        t["all", "pair_absolute"],
        t["all", "small_absolute"],
        t["new", "small_absolute"],
    )
    assert g["saved"] == a["groups"] - b["groups"]
    assert g["lost"] == b["lost"] and g["new_lost"] == c["lost"]
    assert g["advance"] == (
        5 * g["saved"] >= a["groups"]
        and 20 * g["lost"] <= a["active"]
        and g["new_lost"] <= 1
    )
    assert g["offset_gain"] == t["all", "small_relative"]["full"] - b["full"]
    assert g["offset"] == (g["offset_gain"] >= 3)
