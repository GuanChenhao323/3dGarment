"""Reproduce the sign tests, pairing coverage and geometry gains from public rows."""

import csv
import math
from pathlib import Path


def read(stem):
    with (Path(__file__).resolve().parents[1] / "reports" / (stem + ".csv")).open(
        encoding="ascii"
    ) as f:
        return list(csv.DictReader(f))


def test_sign():
    rows = read("plan_confidence_scores")
    z = {(r["mode"], r["metric"]): r for r in rows}
    assert len(z) == len(rows) == 20
    for (m, k), r in z.items():
        a, b = int(r["high_only"]), int(r["low_only"])
        n = a + b
        p = min(1.0, 2 * sum(math.comb(n, j) for j in range(min(a, b) + 1)) / (1 << n))
        assert abs(float(r["p"]) - p) < 5.01e-11
        assert int(r["high"]) - a == int(r["low"]) - b >= 0
        assert n + int(r["high"]) - a <= int(r["pairs"]) <= 250
        assert int(r["orders"]) <= 2 * n and int(r["sizes"]) <= 2 * n
        if k == "given_order":
            o = z[m, "order"]
            assert int(r["pairs"]) == int(o["high"]) - int(o["high_only"])
        else:
            assert r["pairs"] == z[m, "order"]["pairs"]
    main = z["size", "both"]
    sub = z["gather_size", "both"]
    h, l = int(main["high_only"]), int(main["low_only"])
    t = {
        "enough": h + l >= 20,
        "fraction": 3 * h >= 2 * (h + l) > 0,
        "test": float(main["p"]) < 0.05,
        "gathers": int(sub["high_only"]) > int(sub["low_only"]),
    }
    t["study"] = all(t.values())
    assert read("plan_confidence_gate") == [{k: str(int(v)) for k, v in t.items()}]


def test_treatment_changes():
    effects = read("plan_confidence_effects")
    assert len(effects) == 36
    totals = {
        v["arm"]: v for v in read("projected_closure_scores") if v["group"] == "all"
    }
    pairs = {
        r["mode"]: int(r["pairs"])
        for r in read("plan_confidence_scores")
        if r["metric"] == "both"
    }
    for r in effects:
        a, b, n, h, l, d = [
            int(r[k])
            for k in (
                "predicted_sum",
                "equal_sum",
                "n",
                "higher",
                "lower",
                "difference",
            )
        ]
        assert d == a - b and h + l <= n
        if not r["metric"].endswith("_ppm"):
            assert h - l == d
        if r["group"] != "unpaired":
            assert n == pairs[r["mode"]]
    for metric in {r["metric"] for r in effects}:
        sample = [r for r in effects if r["mode"] == "size" and r["metric"] == metric]
        assert len(sample) == 3 and sum(int(r["n"]) for r in sample) == 500
        for arm in ("predicted", "equal"):
            value = sum(int(r[arm + "_sum"]) for r in sample)
            assert (round(value / 500) if metric.endswith("_ppm") else value) == int(
                totals[arm][metric]
            )
