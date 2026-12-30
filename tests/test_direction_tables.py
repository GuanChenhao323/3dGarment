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


def test_direction_edits():
    (coverage,) = records("direction_coverage")
    t = {(r["group"], r["arm"]): r for r in records("direction_edits")}
    assert len(t) == 6
    assert (
        coverage["n"]
        == 500
        == coverage["absent"] + coverage["range"] + coverage["active"]
    )
    assert (
        coverage["clean"] <= coverage["active"] and coverage["up"] <= coverage["active"]
    )
    for (g, k), r in t.items():
        assert (
            coverage[g]
            == r["n"]
            == sum(
                r[f]
                for f in (
                    "linear",
                    "unknown",
                    "degenerate",
                    "cut",
                    "iterations",
                    "accepted",
                    "invalid",
                )
            )
        )
        assert (
            coverage[g + "_within"]
            <= coverage[g + "_raw"]
            <= r["n"] - coverage[g + "_missing"]
        )
        assert 0 <= r["peak_um"] <= 10000
        assert 0 <= r["within_receiver"] <= r["success"] <= r["accepted"]
        assert r["success"] - t[g, "standard"]["success"] == r["gain"] - r["loss"]
        assert r["first_linear"] <= r["linear"]
        assert 0 <= r["calls"] <= 5 * r["n"]
        if g == "clean":
            assert r["accepted"] == r["success"]
    x, y, z = [t["clean", k]["success"] for k in ("standard", "edited", "reflected")]
    assert coverage["advance"] == int(
        y >= x + 5
        and y > z
        and t["active", "edited"]["success"] >= t["active", "standard"]["success"]
    )
