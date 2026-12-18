import csv
from pathlib import Path

import pytest
from draw_strict_sources import SELECTORS, SOURCES, satisfies
from strict_source_tables import compare, decision, tables


def test_complete_cohort_only():
    with pytest.raises(ValueError, match="cohort"):
        tables([{"rank": i} for i in range(1, 500)])


def test_no_vacuous_acceptance():
    assert not satisfies(None, [])


def test_pairing_keeps_ties_and_opposite_changes():
    rows = []
    for a, b in ((0, 1), (1, 0), (1, 0), (0, 0), (1, 1)):

        def result(v):
            return {
                k: v
                for k in (
                    "clean",
                    "t2",
                    "cut",
                    "joint",
                    "common_joint",
                    "source_joint",
                    "iou_ppm",
                    "f1_ppm",
                )
            }

        rows.append({"scores": {"own": {"emitted": result(a), "equal": result(b)}}})
    for z in compare(rows, "own", "emitted", "own", "equal"):
        assert (z["higher"], z["lower"], z["difference"]) == (2, 1, 1)


def test_gate_requires_both_controls():
    by = {m: {"clean": 81} for m in SOURCES}
    by["emitted"].update(clean=82, cut=11, iou_ppm=334460347, f1_ppm=306148847)
    assert decision(by, "own")["screen"]
    for key in ("equal", "procedure"):
        by[key]["clean"] = 82
        assert not decision(by, "own")["screen"]
        by[key]["clean"] = 81
    by["emitted"]["iou_ppm"] -= 1
    assert not decision(by, "own")["screen"]


def read(k):
    path = (
        Path(__file__).resolve().parents[1]
        / "reports"
        / ("strict_source_" + k + ".csv")
    )
    with path.open(encoding="ascii") as f:
        return [
            {k: int(v) if v.lstrip("-").isdigit() else v for k, v in r.items()}
            for r in csv.DictReader(f)
        ]


def test_public_conservation():
    scores = {(r["selector"], r["source"]): r for r in read("scores")}
    assert set(scores) == {(k, m) for m in SOURCES for k in SELECTORS}
    for (k, m), r in scores.items():
        assert r["n"] == 500 and r["rejected"] == 32
        assert 0 <= r["past_ten"] <= r["swaps"] <= 468
        assert r["joint"] == r["source_joint" if k == "own" else "common_joint"]
        assert max(r["source_joint"], r["common_joint"]) <= r["clean"] <= r["t2"]
        if m in ("emitted", "ease_floor"):
            assert all(
                v == scores["own", m][f] for f, v in r.items() if f != "selector"
            )
    for d in read("gate"):
        k = d["selector"]
        assert d == decision({m: scores[k, m] for m in SOURCES}, k)
    pairs = read("pairs")
    assert len(pairs) == 104
    for d in pairs:
        key = d["metric"]
        a = scores[d["selector"], d["source"]]
        b = scores[d["control_selector"], d["control"]]
        assert a[key] - b[key] == d["difference"]
        assert d["higher"] + d["lower"] <= 468
        if not key.endswith("_ppm"):
            assert d["difference"] == d["higher"] - d["lower"]
