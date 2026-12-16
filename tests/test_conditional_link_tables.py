import csv
from pathlib import Path


def read(tag):
    p = Path(__file__).resolve().parents[1] / "reports" / (tag + ".csv")
    with p.open(encoding="ascii", newline="") as f:
        return [
            {k: int(v) if v.lstrip("-").isdigit() else v for k, v in r.items()}
            for r in csv.DictReader(f)
        ]


SIZES = {"all": 500, "unseen": 111, "new_order": 62, "prior": 388, "new_graph": 34}


def test_structures():
    scores = {(r["support"], r["method"]): r for r in read("conditional_scores")}
    assert len(scores) == 15
    for (tag, k), r in scores.items():
        assert r["n"] == SIZES[tag] == r["valid"]
        assert r["valid"] == r["fewer"] + r["extra"] + r["stitches"]
        assert (
            r["exact"]
            <= r["collapsed"]
            <= r["oriented"]
            <= r["sewn_order"]
            <= r["incidence"]
            <= r["both"]
            <= min(r["stitches"], r["panels"])
        )
        assert r["under"] >= r["fewer"] and r["over"] >= r["extra"]
    pairs = read("conditional_pairs")
    assert len(pairs) == 135
    for p in pairs:
        a, b = [scores[p["support"], p[k]] for k in ("method", "control")]
        diff = a[p["metric"]] - b[p["metric"]]
        assert diff == p["higher"] - p["lower"]
        assert p["higher"] + p["lower"] + p["tied"] == p["n"] == a["n"]
        assert round(diff * 1e6 / p["n"]) == p["ppm"]
        assert p["lo_ppm"] <= p["ppm"] <= p["hi_ppm"]
    old = next(
        r
        for r in read("bundles_structure_scores")
        if r["method"] == "joint" and r["support"] == "all"
    )
    new = scores["prior", "joint"]
    for k in old.keys() & new.keys() - {"support"}:
        assert old[k] == new[k]


def test_independent_uniqueness():
    raw = {(r["support"], r["metric"]): r for r in read("mask_freedom")}
    exact = {(r["support"], r["metric"]): r for r in read("mask_certificate_freedom")}
    assert len(raw) == len(exact) == 20
    for (s, k), r in exact.items():
        b = raw[s, k]
        assert r["n"] == SIZES[s] == r["unsupported"] + r["empty"] + r["feasible"]
        assert r["limited"] == 0 and b["limited"] == r["feasible"] - b["feasible"]
        assert r["forced"] + r["ambiguous"] == r["feasible"]
        assert r["forced"] == b["forced"] == r["correct"] and r["uncompiled"] == 0
    pairs = read("mask_certificate_pairs")
    assert len(pairs) == 40
    for r in pairs:
        assert r["image"] - r["shift"] == r["higher"] - r["lower"]
        assert r["n"] == r["higher"] + r["lower"] + r["same"]
        f = exact.get((r["support"], r["metric"]))
        if f:
            assert f["correct"] <= min(r["image"], r["shift"])
            assert r["higher"] + r["lower"] <= f["ambiguous"]


def test_frozen_predicted_masks():
    scores = {(r["support"], r["method"]): r for r in read("conditional_scores")}
    rows = read("predicted_masks_scores")
    assert len(rows) == 10
    for r in rows:
        score = scores[r["support"], r["method"]]
        assert r["n"] == r["shift_valid"] == score["n"]
        assert r["n"] - score["both"] == r["wrong_counts"]
        assert r["wrong_counts"] + r["wrong_degrees"] + r["incidence"] == r["n"]
        assert r["forced_wrong"] == r["unresolved"] == 0
        assert r["fixed_flip"] <= r["fixed_pair"] <= r["forced"] <= r["n"]
        assert r["locked_miss"] <= min(r["forced"], r["n"] - r["incidence"])
        assert r["shift_incidence"] <= score["incidence"]
        for k in ("incidence", "oriented", "exact"):
            assert r[k] == score[k]
            assert r[k] - r["shift_" + k] == r["gain_" + k] - r["lost_" + k]
