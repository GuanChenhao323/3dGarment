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


def test_gap_intervention():
    rows = records("gap_edit")
    (g,) = records("gap_edit_gate")
    assert g["presence"] + g["mixed"] + g["count"] == 204
    assert g["same"] == 1043
    for r in rows:
        assert r["n"] == 139 and r["ports"] == 7444
        assert r["helped"] + r["hurt"] <= r["edited"] <= 139
    t = {r["arm"]: r["mean_um"] for r in rows}
    a, p, c, b = [t[k] for k in ("original", "presence", "count", "both")]
    assert a == 33453 and g["gap_um"] == 1866
    assert abs(g["presence_um"] - (a - p + c - b) / 2) <= 1.5
    assert abs(g["count_um"] - (a - c + p - b) / 2) <= 1.5
    assert abs(g["left_um"] + g["presence_um"] + g["count_um"] - g["gap_um"]) <= 2
    (both,) = [r for r in rows if r["arm"] == "both"]
    if g["choice"] != "stop":
        assert both["helped"] > both["hurt"] and not any(r["overflow"] for r in rows)
        assert 2 * (a - b) >= g["gap_um"] and 3 * g[g["choice"] + "_um"] >= 2 * (a - b)
