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


def test_order_comparison():
    scores = records("paired_order_scores")
    t = {(r["method"], r["order"]): r for r in scores}
    assert len(t) == len(scores) == 12
    for old in records("paired_fallback_scores"):
        a, b = (t[old["method"], s] for s in ("original", "reverse"))
        assert all(a[k] == v for k, v in old.items())
        assert a["n"] == b["n"] == 500 and a["rejected"] == b["rejected"]
        assert b["strict"] <= min(b["t2"], b["complete"])
        for k in ("t2", "complete", "strict"):
            assert b[k] - a[k] == b[k + "_gain"] - b[k + "_loss"]
            assert (
                b[k + "_gain"] + b[k + "_loss"]
                <= b["changed"]
                <= b["n"] - b["rejected"]
            )
    pairs = records("paired_order_differences")
    assert len(pairs) == len({(r["control"], r["metric"]) for r in pairs}) == 15
    for v in pairs:
        for order, prefix in (("original", "orig"), ("reverse", "rev")):
            a, b = (t[k, order] for k in ("program_emitted", v["control"]))
            assert (
                a[v["metric"]] - b[v["metric"]]
                == v[prefix + "_gain"] - v[prefix + "_loss"]
            )
        assert (
            v["net_change"]
            == v["rev_gain"] - v["rev_loss"] - v["orig_gain"] + v["orig_loss"]
        )
        assert v["contrast_changes"] <= v["outcome_changes"] <= 500
        if v["control"] == "geometry_raw" and v["metric"] == "t2":
            assert (v["orig_gain"], v["orig_loss"]) == (37, 9)
