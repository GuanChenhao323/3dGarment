import csv
import math
from pathlib import Path

import numpy as np
import pytest
from edge_balance_tables import gate
from fit_edge_balance import features, keys, model, role, scale
from grade_edge_balance import evaluate_lengths
from predict_edge_balance import options, predict, reconstruct


def test_held_scale():
    a, b = ["a", 2], ["b", 1]
    for kind, v in [("gather", 1.6), ("ease", 0.2)]:
        x = np.array(role([kind, a, b, v]))
        np.testing.assert_allclose(x, -np.array(role([kind, b, a, v])))
        u, r = reconstruct(65, (x[1] + x[3]) / 10)
        assert u / r == pytest.approx(v + (kind == "ease"))
        assert scale(u, r) == pytest.approx(65)
    assert reconstruct(50, 0) == [50, 50]
    assert scale(0, 10) == 1
    assert reconstruct(100, 100)[0] == pytest.approx(math.sqrt(10) * 100)


def test_common_gram():
    x = np.array(
        [features(m, [0, 0, j, j * 2]) for m in (40, 200, 600) for j in (-1, 0, 1)]
    )
    z = x[:, 5] / 5
    rows = np.column_stack([x, z])
    fit = model(rows.T @ rows)
    assert fit["n"] == 9
    for k, n in (("rule", 7), ("blind", 3)):
        y = np.vstack((x[:, :n], np.eye(n)[1:]))
        expected = np.linalg.lstsq(y, np.r_[z, np.zeros(n - 1)], rcond=None)[0]
        np.testing.assert_allclose(fit[k], expected, atol=1e-10)
    assert predict(40, fit) == pytest.approx([40, 40])
    assert predict(40, fit, [0, 0, 1, 2])[0] > 40


def test_shift_guard_and_backoff():
    words = keys(("a", 0), ("b", 1), 1, {"a": 2, "b": 3})
    fit = {"blind": [0] * 3, "rule": [0] * 6 + [0.1]}
    item = {
        "raw": [50, 200],
        "keys": words,
        "emitted": [0, 0, 1, 2],
        "procedure": [0] * 4,
    }
    other = {**item, "emitted": [0, 0, -1, -2]}
    results, which = options(item, other, {"all": fit})
    assert which == "all"
    assert results["emitted"] == pytest.approx(results["shift"][::-1])
    assert results["emitted"] == pytest.approx(results["direct"])
    assert results["blind"] == results["procedure"] == [100, 100]
    with pytest.raises(ValueError):
        options(item, {**other, "keys": ["bad"]}, {"all": fit})


def test_order_preserves_reference_error():
    a = evaluate_lengths("gather", 2, True, [90, 210], [100, 200])
    b = evaluate_lengths("gather", 2, False, [90, 210], [100, 200])
    assert a["error"] == b["error"] == 20
    assert a["hit"] and not a["blocked"]
    assert not b["hit"] and b["blocked"]
    assert evaluate_lengths("ease", 0.2, False, [100, 100], [100, 100])["hit"]


def test_length_gate_and_counts():
    def read(name):
        with (Path(__file__).resolve().parents[1] / "reports" / (name + ".csv")).open(
            encoding="utf8"
        ) as f:
            return list(csv.DictReader(f))

    by = {
        r["method"]: {k: int(v) for k, v in r.items() if k != "method"}
        for r in read("edge_balance_scores")
    }
    assert gate(by) == int(read("edge_balance_gate")[0]["realize"]) == 1
    for m, v in by.items():
        details = [r for r in read("edge_balance_details") if r["method"] == m]
        for classes in (
            ("ease", "gather", "seam_equal"),
            ("correct", "wrong_role", "wrong_amount"),
        ):
            for k in ("matched", "blocked", "hit"):
                assert (
                    sum(int(r[k]) for r in details if r["support"] in classes) == v[k]
                )
    by["emitted"]["full"] = by["shift"]["full"]
    assert not gate(by)
