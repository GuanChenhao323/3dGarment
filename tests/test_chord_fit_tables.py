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


def test_paired_fit():
    expected = next(
        r["whole"] for r in records("chord_support") if r["group"] == "sewn"
    )
    rows = records("chord_fit")
    assert len(rows) == 6
    assert {(r["context"], r["fit"]) for r in rows} == {
        (k, j)
        for k in ("teacher", "exposed")
        for j in ("teacher", "exposed", "original")
    }
    assert {r["n"] for r in rows} == {expected}
    assert len({r["ports"] for r in rows}) == 1
    assert all(r["mean_um"] >= 0 and r["ports"] > r["n"] for r in rows)
