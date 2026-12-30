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


def test_paired_margins():
    records_all = records("paired_margin_scores")
    original = {r["method"]: r for r in records("paired_fallback_scores")}
    scores = {(r["method"], r["metric"]): r for r in records_all}
    assert len(scores) == len(records_all) == 18
    assert len({r["duplicate"] for r in records_all}) == 1
    for (k, f), r in scores.items():
        assert r["n"] == 500 and r["original"] == original[k][f]
        assert r["rejected"] == original[k]["rejected"] <= r["never"]
        assert r["always"] + r["sometimes"] + r["never"] == 500
        assert 0 <= r["sometimes"] <= r["duplicate"] <= 500
        assert r["always"] <= r["original"] <= 500 - r["never"]
        assert 2000 * r["always"] <= r["mean_ppm"] <= 2000 * (500 - r["never"])
        assert scores[k, "strict"]["mean_ppm"] <= r["mean_ppm"]
    pairs = records("paired_margin_contrasts")
    assert len(pairs) == len({(v["control"], v["metric"]) for v in pairs}) == 15
    for v in pairs:
        a, b = (scores[k, v["metric"]] for k in ("program_emitted", v["control"]))
        assert v["orig_net"] == a["original"] - b["original"]
        assert v["lo_ppm"] <= v["diff_ppm"] <= v["hi_ppm"]
        assert abs(a["mean_ppm"] - b["mean_ppm"] - v["diff_ppm"]) <= 1
