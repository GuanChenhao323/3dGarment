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


def test_independent_attribution():
    rows = records("conditioned_count_attribution")
    maps = {(r["group"], r["same_map"]): r for r in records("conditioned_count_maps")}
    assert (
        len(rows) == len({(r["group"], r["same_map"]) for r in rows}) == len(maps) == 6
    )
    for r in rows:
        base = maps[r["group"], r["same_map"]]
        assert r["n"] == base["n"] and base["self_pass_loss"] == 0
        assert (
            r["self_gains"]
            == base["self_pass_gain"]
            == sum(
                r[m] for m in ("incomplete", "wrong_program", "not_verified", "joint")
            )
        )
        assert r["joint"] == base["joint_gain"] == r["joint_over_10mm"]
        assert 0 <= r["new_cut"] <= r["cut_fail"] <= r["self_gains"]
        assert (
            0 <= r["over_100mm"] <= r["over_50mm"] <= r["over_10mm"] == r["self_gains"]
        )
    a = [r for r in rows if r["group"] == "all"]
    assert [
        sum(r[m] for r in a)
        for m in (
            "self_gains",
            "incomplete",
            "wrong_program",
            "not_verified",
            "joint",
            "new_cut",
        )
    ] == [157, 133, 23, 0, 1, 10]
