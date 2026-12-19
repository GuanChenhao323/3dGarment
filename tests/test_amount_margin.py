import numpy as np
from estimate_amount_margin import Kernel
from fit_contour_amounts import Pool

from tests.test_plan_evidence_tables import read


def test_average_tolerance_kernel():
    rng = np.random.default_rng(17)
    for kind in ("ease", "gather"):
        for n in (1, 8, 37, 128):
            t = rng.integers(0, 21, n) / 100 + (1.1 if kind == "gather" else 0)
            d, r = rng.uniform(0.0, 500.0, (2, n))
            r[0] = 0
            obs = list(zip(t, d, r, strict=True))
            k = Kernel(obs, kind, Pool(obs, kind))
            weights = rng.uniform(0, 1, n)
            err = abs(np.unique(t)[:, None] - t) * r / (t + int(kind == "ease"))
            expected = np.maximum(0, 1 - err / 3) @ weights
            np.testing.assert_allclose(
                k.scores(weights), expected, atol=1e-9, rtol=1e-11
            )


def test_three_precision_levels():
    rows = read("amount_margin")
    d = {(r["drawing"], r["reader"], r["metric"], r["mm"]): r for r in rows}
    assert len(d) == len(rows) == 24
    c = {r["method"]: r for r in read("continued_roles_scores") if r["group"] == "all"}
    for (arm, k, metric, mm), r in d.items():
        control = c[
            {
                "geometry": {"model": "C", "lookup": "G"},
                "program": {"model": "E", "lookup": "P"},
            }[arm][k]
        ]
        assert r["matched"] == control["matched"]
        assert (
            r["n"] == 500 and r["changed"] >= r["higher_designs"] + r["lower_designs"]
        )
        if mm == 3:
            assert (
                r["contour"] == control["correct" if metric == "hits" else "full_rule"]
            )
        else:
            for f in ("contour", "margin"):
                assert r[f] <= d[arm, k, metric, mm + 1][f]
        if metric == "full":
            assert (
                r["margin"] - r["contour"] == r["higher_designs"] - r["lower_designs"]
            )
            if k == "model" and mm == 3:
                assert r["margin"] - r["contour"] == -4
