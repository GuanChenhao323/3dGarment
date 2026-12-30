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


def test_production_matches_reference_audit():
    rows = records("reference_order_t2")
    t = {(r["group"], r["arm"]): r for r in rows}
    assert len(t) == len(rows) == 6
    old = [
        r
        for r in records("height_target_controls")
        if r["subset"] == "all" and r["side"] == "reference"
    ]
    assert len(old) == 3
    for q in old:
        a, b = (t[q["group"], s] for s in ("original", "reverse"))
        assert a["n"] == b["n"] == q["n"] == q["complete"] == a["complete"]
        assert (
            a["stitches"]
            == b["stitches"]
            == a["matched"]
            == b["matched"] + b["fallback"]
        )
        assert a["t2"] == a["strict"] and a["fallback"] == 0
        assert b["changed"] == q["changed"]
        assert b["complete"] == q["complete"] + q["gain"] - q["loss"]
        assert b["t2"] - a["t2"] == b["t2_gain"] - b["t2_loss"]
        assert b["only_fallback_error"] <= b["lost_with_fallback_error"] <= b["t2_loss"]
        assert b["t2_gain"] + b["t2_loss"] <= b["changed"]
        assert b["strict"] <= min(b["complete"], b["t2"])
