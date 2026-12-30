import csv
from pathlib import Path


def records(name):
    with (
        Path(__file__)
        .resolve()
        .parents[1]
        .joinpath("reports", name + ".csv")
        .open(encoding="utf8") as f
    ):
        return [
            {k: int(v) if v.lstrip("-").isdigit() else v for k, v in r.items()}
            for r in csv.DictReader(f)
        ]


def test_generated_chord_support():
    t = {v["group"]: v for v in records("chord_support")}
    (g,) = records("chord_choice")
    assert len(t) == 5 and t["all"]["n"] == 1024
    for k, s in t["all"].items():
        if k != "group":
            assert s == sum(r[k] for name, r in t.items() if name != "all")
    for r in t.values():
        assert r["whole"] <= r["n"]
        assert r["unique_panels"] <= r["panels"]
        assert r["unique_panels"] <= r["unique_ports"] <= r["ports"]
    assert t["all"]["identical"] == t["exact"]["identical"]
    assert t["miss"]["unique_ports"] == t["reject"]["unique_ports"] == 0
    assert (
        g["whole"] == t["sewn"]["whole"] and g["panels"] == t["sewn"]["unique_panels"]
    )
    assert g["choice"] == (
        "whole" if g["whole"] >= 32 else "partial" if g["panels"] >= 100 else "other"
    )
