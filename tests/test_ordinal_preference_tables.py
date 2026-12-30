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


def test_score_attribution_closes():
    controls = {
        (r["group"], r["arm"], r["metric"]): r
        for r in records("ordinal_pairs")
        if r["control"] == "height"
    }
    data = records("ordinal_preference")
    assert len(data) == len({(r["group"], r["arm"], r["metric"]) for r in data}) == 8
    for r in data:
        k = r["group"], r["arm"], r["metric"]
        assert (
            r["lost"]
            == controls[k]["lower"]
            == sum(r[x] for x in ("strict", "absent", "same", "other"))
        )
        assert r["own"] <= r["feasible"] <= r["n"]
        assert r["absent"] <= r["n"] - r["feasible"]
        assert r["same_links"] <= r["same_roster"] <= r["strict"]
        assert r["same_links"] <= r["stable_links"] <= r["lost"]
        assert r["same"] <= r["same_options"] <= r["lost"]
