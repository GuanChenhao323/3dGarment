"""Check paired totals and geometry diagnostics without any private drawings."""

import csv
from pathlib import Path


def rows(name):
    p = Path(__file__).resolve().parents[1] / "reports" / f"curve_{name}.csv"
    with p.open(encoding="ascii", newline="") as stream:
        return [
            {k: int(v) if v.lstrip("-").isdigit() else v for k, v in r.items()}
            for r in csv.DictReader(stream)
        ]


def test_paired_span_totals():
    values = {r["method"]: r for r in rows("span_scores")}
    assert len(values) == 14
    for method, r in values.items():
        assert r["n"] == 16
        assert 4 * r["complete"] <= r["matched"] <= r["available"] <= r["joins"] == 64
        assert r["tight"] <= r["matched"]
        assert 0 <= r["cut"] <= 16
        if method.endswith(("_raw", "_edited")):
            assert r["added"] == 0
        else:
            assert r["added"] == 32 and r["gaps"] == 16 and r["drift_nm"] <= 10
        for k in ("near_5", "near_10", "near_20"):
            assert 0 <= r[k] <= r["added"]
    pairs = rows("span_pairs")
    assert (
        len({(r["method"], r["control"], r["metric"]) for r in pairs})
        == len(pairs)
        == 60
    )
    for r in pairs:
        assert r["higher"] + r["lower"] + r["tied"] == r["n"] == 16
        f = r["metric"]
        assert values[r["method"]][f] - values[r["control"]][f] == r["delta"]


def test_continuous_bounds():
    bounds = {(r["method"], r["radius"]): r for r in rows("bound_scores")}
    assert len(bounds) == 24
    for r in bounds.values():
        assert r["n"] == 16 and r["joins"] == 64
        assert 4 * r["all_four"] <= r["upper"] <= 4 * r["any_join"] <= 64
        assert r["inside"] <= r["upper"]
    for arm in ("geometry", "program"):
        for radius in (5, 10, 20, 50):
            v = [
                bounds[arm + "_" + k, radius]["upper"]
                for k in ("fixed", "permuted", "symmetric")
            ]
            assert sorted(v) == v
        for k in ("fixed", "permuted", "symmetric"):
            v = [bounds[arm + "_" + k, radius]["upper"] for radius in (5, 10, 20, 50)]
            assert sorted(v) == v
    scales = rows("scale_scores")
    assert len(scales) == 18
    for r in scales:
        assert r["identity"] == r["joins"] == 64
        assert 4 * r["complete"] <= r["lower"] <= r["upper"] <= 64
        assert r["complete"] <= r["possible"] <= 16
        assert r["max_um"] <= 261
        if r["method"].endswith("_native"):
            b = bounds[r["method"].replace("_native", "_symmetric"), r["radius"]]
            assert r["lower"] <= b["upper"] and b["inside"] <= r["upper"]


def test_single_drawing_coverage():
    body = rows("library_scores")
    assert len(body) == 12
    for r in body:
        assert r["identity"] == r["joins"] == 64
        assert r["n"] == 16 and r["drawings"] == 191
        assert 4 * r["complete"] <= r["best"] <= 4 * r["any_hit"] <= 64
        assert r["any_hit"] <= r["candidates"] <= 191 * r["any_hit"]
    for m in ("native", "symmetric", "area", "box"):
        v = [
            r["best"]
            for r in sorted(body, key=lambda r: r["radius"])
            if r["method"] == m
        ]
        assert len(v) == 3 and v == sorted(v)
