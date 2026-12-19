import numpy as np
from audit_shared_amounts import classify, repeated
from fit_bundle_axis import fit, grid, project

from tests.test_plan_evidence_tables import read


def test_axis_shares_value_but_keeps_constant_and_unseen_cases():
    x = np.arange(12, dtype=float).reshape(6, 2)
    t = np.linspace(0.1, 0.6, 6)
    y = np.column_stack([t, t, np.zeros(6)])
    w = fit(x, y)
    np.testing.assert_allclose(grid(w)[:, 0], grid(w)[:, 1])
    np.testing.assert_allclose(grid(w)[:, 2], 0)
    assert grid(w).shape == (33, 3)
    np.testing.assert_allclose(project(w, np.ones(3) * 100), y[-1])
    for p in y:
        np.testing.assert_allclose(project(w, p), p)
    group, mask, v = classify(y)
    assert group == "many" and repeated(v, mask)
    v[1, 0] += 0.01
    assert not repeated(v, mask)
    w = fit(x[:1], y[:1])
    np.testing.assert_allclose(project(w, np.ones(3)), y[0])


def test_bundle_axis_tables():
    counts = {
        (r["support"], r["seed"]): r
        for r in read("typedbound_counts")
        if r["model"] == "typed"
    }
    scores = {
        (r["support"], r["seed"], r["method"]): r for r in read("axisgrade_scores")
    }
    assert len(scores) == 45
    for (s, j, m), v in scores.items():
        base = counts[s, j]
        ref = scores[s, j, "median"]
        assert v["n"] == base["n"]
        assert ref["possible"] == base["operations_three"]
        assert ref["named"] == base["operations_named"]
        assert v["named"] <= v["possible"] <= base["operations_side"]
        assert (
            v["hit"]
            <= v["directed"]
            == ref["directed"]
            <= v["matched"]
            == ref["matched"]
        )
    bounds = read("axisgrade_bounds")
    assert len(bounds) == len(counts)
    for r in bounds:
        x = counts[r["support"], r["seed"]]
        assert r["mapped"] == x["mapped"]
        assert (
            x["operations_three"]
            == r["median"]
            <= r["fixed_grid"]
            <= r["predicted_side"]
            == x["operations_side"]
        )
        assert (
            x["bundle_three"]
            == r["vocabulary"]
            <= r["free_grid"]
            <= r["vocabulary_side"]
            == x["bundle_side"]
        )
        assert r["fixed_grid"] <= r["free_grid"] <= r["mapped"]
    pairs = read("axisgrade_pairs")
    assert len(pairs) == 108
    for x in pairs:
        s, j, m, c, k = (
            x[t] for t in ("support", "seed", "method", "control", "metric")
        )
        assert x["gain"] - x["loss"] == scores[s, j, m][k] - scores[s, j, c][k]
    for x in read("axisgrade_mean"):
        g = [
            r
            for r in pairs
            if all(r[k] == x[k] for k in ("support", "method", "control", "metric"))
        ]
        assert len(g) == 3
        assert (
            abs(
                sum(r["gain"] - r["loss"] for r in g) * 1e6 / (3 * x["n"])
                - x["delta_ppm"]
            )
            <= 0.501
        )


def test_repeated_amounts():
    g = {r["group"]: r for r in read("sharedamount_training")}
    assert sum(r["cells"] for r in g.values()) == 3207
    assert sum(r["stitches"] for r in g.values()) == 301662
    many = g["many"]
    assert many["cells"] == many["identical"]
    assert many["instances"] == many["shared_instances"]
    assert many["variable"] >= 2 * many["instances"]
    (v,) = read("sharedamount_validation")
    assert v["designs"] == 500
    assert 0 < v["covered"] <= v["tested"] <= v["total"] - v["unknown"]
    assert v["different"] == v["exceptions"] == 0
