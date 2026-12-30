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


def test_amount_bindings():
    rows = {r["support"]: r for r in records("channel_checks")}
    for k, v in rows["all"].items():
        if k == "support":
            continue
        assert v == rows["five"][k] + rows["others"][k]
        assert rows["five"][k] == rows["ease"][k] + rows["gather"][k]
    for r in records("channel_transitions"):
        s = rows[r["support"]]
        assert r["gain"] + r["loss"] + r["tie"] == s["n"]
        assert r["gain"] - r["loss"] == s["original"] - s[r["control"]]
    for r in records("paired8_amount_scores"):
        if r["arm"] == "program":
            assert r["verified"] == rows["all"][r["method"]]
    for r in records("paired8_lookup_scores"):
        if r["method"] == "program_emitted":
            for k in ("joint", "own", "full_rule"):
                assert rows["all"][k] == r[k]
    assert (
        rows["five"]["joint"] == 2
        and rows["ease"]["fixed"] == 0
        and rows["gather"]["fixed"] == 1
    )
    assert (rows["all"]["fixed"], rows["all"]["fixed_joint"]) == (69, 63)
