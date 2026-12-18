import csv
from pathlib import Path

import numpy as np
import pytest
from audit_amount_prior import compatible, diagnostics
from compare_visible_repairs import pair
from execute_amount_prior import replace_values
from grade_reachable_amounts import gate
from reachable_amount_decoder import attainable, overlap, predict
from seam_reach import floor_error

from sewable.gen.stitch_program import compact


@pytest.mark.parametrize("kind", ["ease", "gather"])
def test_closed_overlap(kind):
    rng = np.random.default_rng(13)
    for _ in range(80):
        length = rng.uniform(1, 400)
        v = rng.integers(0, 51, 12) / 100 + 1.1 * (kind == "gather")
        w = rng.integers(1, 6, len(v))
        raw = v[0]
        got = overlap(kind, raw, length, v, w)
        width = (v + int(kind == "ease")) * (3 / length)
        lo = np.maximum(v - width, 1.1 if kind == "gather" else 0)
        hi = np.minimum(v + width, np.inf if kind == "gather" else 0.5)

        def weight(x, w=w, lo=lo, hi=hi):
            return w[(lo <= x) & (x <= hi)].sum()

        assert weight(got) == max(weight(x) for x in np.r_[lo, hi])
        if weight(raw) == weight(got):
            assert got == raw


def test_isolated_boundary():
    assert overlap("gather", 1.1, 15, np.array([1.25, 1.875]), np.ones(2)) == 1.5
    assert overlap("ease", 0.1, 0, np.array([0.3]), np.ones(1)) == 0.1


@pytest.mark.parametrize("kind", ["ease", "gather"])
def test_interval_relaxation(kind):
    rng = np.random.default_rng(1)
    amounts = np.linspace(0, 0.5, 20) + 1.1 * (kind == "gather")
    for _ in range(45):
        bands = np.sort(rng.random((2, 2)) * 400, axis=1)
        keep = attainable(kind, amounts, bands)
        assert keep.tolist() == [
            floor_error([kind, 0, 1, x], *bands) <= 3.000001 for x in amounts
        ]
        for x in amounts[keep]:
            assert compatible(kind, x, 250, bands)


def test_continuous_overlap_and_exclusion():
    assert compatible("gather", 2, 100, [[209, 209], [100, 100]])
    assert not compatible("gather", 2, 100, [[220, 220], [100, 100]])
    assert not compatible("ease", 0.5, 100, [[60, 80], [100, 100]])
    op = ["ease", ["a", 0], ["b", 1], 0.1]
    row = {
        "bands": [[140, 140], [100, 100]],
        "values": {"emitted": 0.1, "prior": 0.1, "reach": 0.45},
        "empty": [],
    }
    d = diagnostics(op, 0.1, 100, row, np.array([0.1, 0.45]))
    assert d["lost_prior_blocked"] == d["lost_disjoint"] == d["lost_removed"] == 1


def test_backoff_and_empty():
    keys = {"exact": "x", "named": "n", "kind": "gather"}
    item = (keys, [[1, 2], [100, 110]], 100, ["gather", ["a", 0], ["b", 0], 1.9])
    p = predict(
        item, item, {"x": np.array([[1.5], [9]]), "n": np.array([[1.2], [10]])}, 4
    )
    assert p["level"] == "named" and p["empty"] == ["reach", "shift"]
    assert p["values"]["reach"] == 1.9
    assert p["values"]["prior"] == pytest.approx(1.2)
    old = item[-1]
    updated = replace_values([old], {compact(pair(*old[1:3])): p})
    assert updated[0][:3] == old[:3] and old[3] == 1.9


def test_gate_and_tables():
    def read(name):
        with (Path(__file__).resolve().parents[1] / "reports" / (name + ".csv")).open(
            encoding="utf8"
        ) as f:
            return list(csv.DictReader(f))

    z = {
        r["method"]: {k: int(r[k]) for k in ("correct", "full")}
        for r in read("reachable_amount_scores")
        if r["support"] == "all"
    }
    assert gate(z) == int(read("reachable_amount_gate")[0]["advance"]) == 0
    z["reach"]["full"] = 72
    assert gate(z) == 1
    z["reach"]["correct"] = 6556
    assert gate(z) == 0
    a, b = read("prior_execution")[:2]
    for r in read("prior_execution_pairs"):
        if r["support"] == "all":
            k = r["measure"]
            assert int(b[k]) - int(a[k]) == int(r["gain"]) - int(r["loss"])
    d = read("amount_filter_audit")[0]
    assert int(d["prior_gained"]) - int(d["prior_lost"]) == 1
    assert int(d["disjoint"]) <= int(d["exact_blocked"])
