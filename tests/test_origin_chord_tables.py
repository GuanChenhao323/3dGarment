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


def test_origin_scores():
    t = {r["arm"]: r for r in records("origin_chords")}
    a, c, o, b, y = [t[k] for k in ("original", "counts", "origin", "both", "teacher")]
    assert [a["mean_um"], c["mean_um"], y["mean_um"]] == [33453, 33399, 31587]
    assert b["panels_shifted"] == 61
    for r in t.values():
        assert r["n"] == 139 and r["ports"] == 7444 and r["helped"] + r["hurt"] <= 139
    (g,) = records("origin_chord_gate")
    assert abs(g["counts_um"] + g["origin_um"] - a["mean_um"] + b["mean_um"]) <= 2
    assert (
        abs(
            2 * g["origin_um"]
            - a["mean_um"]
            + o["mean_um"]
            - c["mean_um"]
            + b["mean_um"]
        )
        <= 3
    )
    if g["exact"] == 139:
        for k in ("mean_um", "garment_um", "helped", "hurt"):
            assert b[k] == y[k]
    assert g["advance"] == int(
        2 * (a["mean_um"] - o["mean_um"]) >= a["mean_um"] - y["mean_um"]
        and o["garment_um"] < a["garment_um"]
        and o["helped"] > o["hurt"]
    )
