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


def test_target_order_accounting():
    stages = records("height_target_stages")
    assert len(stages) == len({(v["group"], v["category"]) for v in stages}) == 18
    controls = records("height_target_controls")
    t = {(v["group"], v["subset"], v["side"]): v for v in controls}
    assert len(t) == len(controls) == 12
    previous = {
        r["group"]: r
        for r in records("count_transfer_scores")
        if r["arm"] == "predicted"
    }
    for group, r in previous.items():
        seq = [a for a in stages if a["group"] == group]
        assert sum(z["n"] for z in seq) == r["n"]
        assert sum(z["complete"] for z in seq) == r["complete"]
        assert all(
            z["panel_fail"] + z["edge_fail"] + z["complete"] == z["n"] for z in seq
        )
        assert (
            sum(z["n"] for z in seq if z["category"] in ("free", "exact"))
            == r["oriented"]
        )
        assert (
            sum(
                z["n"] - z["complete"]
                for z in seq
                if z["category"] in ("free", "exact")
            )
            == r["unmapped"]
        )
        for side in ("reference", "height"):
            assert t[group, "signed_miss", side]["n"] == r["unmapped"]
            assert t[group, "all", side]["n"] == r["n"]
        assert t[group, "all", "height"]["complete"] == r["complete"]
        assert t[group, "signed_miss", "height"]["complete"] == 0
    for v in controls:
        assert (
            max(v["gain"], v["swap_gain"])
            <= v["any_gain"]
            <= min(v["gain"] + v["swap_gain"], v["n"] - v["complete"])
        )
        assert (
            max(v["loss"], v["swap_loss"])
            <= v["any_loss"]
            <= min(v["loss"] + v["swap_loss"], v["complete"])
        )
        assert v["swap_changed"] <= v["duplicates"] <= v["n"]
        assert v["changed"] <= v["reversed"] <= v["n"]
