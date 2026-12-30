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


def test_tied_selection():
    outcomes = {(r["group"], r["arm"]): r for r in records("ordinal_scores")}
    full = {
        (r["group"], r["arm"], r["ring"]): r["full"] for r in records("boundary_order")
    }
    choices = {(r["group"], r["arm"]): r for r in records("ordinal_ties")}
    assert len(choices) == 4
    for g in ("all", "novel"):
        x = choices[g, "tied"]
        y = choices[g, "best"]
        assert x["use_height"] == x["ties"] == y["ties"] <= y["use_height"] <= x["n"]
    pairs = records("ordinal_tie_pairs")
    assert (
        len(pairs)
        == len({(r["group"], r["arm"], r["control"], r["metric"]) for r in pairs})
        == 48
    )
    for r in pairs:
        g, k, b, m = r["group"], r["arm"], r["control"], r["metric"]
        previous = (
            full[g, b, m.split("_")[0]] if m.endswith("_full") else outcomes[g, b][m]
        )
        a = choices[g, k]
        assert r["gain"] - r["loss"] == a[m] - previous
        assert r["gain"] + r["loss"] <= (
            a["use_height"] if b == "rank" else a["n"] - a["use_height"]
        )
        if m == "oriented" and b == "height":
            assert not r["gain"]
