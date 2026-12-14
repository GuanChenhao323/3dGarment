"""Reconcile closure/solver interactions and public aggregate denominators."""

from tests.test_completed_tables import rows
from tests.test_contact_guidance_tables import index


def test_unchanged_models():
    z = index("design_scalar_scores", "support", "method")
    orig = index("role_amount_scores", "support", "method")
    earlier = index("drawn_requests", "support", "method")
    limits = index("endpoint_pinned", "support", "stage")
    for (t, m), r in z.items():
        assert r["valid"] + r["solver_failed"] + r["generation_rejected"] == r["n"]
        assert r["stable_verified"] <= r["verified"] <= r["strict"] <= r["t2"]
        assert r["self_joint"] <= min(r["self_verified"], r["joint"]) <= r["verified"]
        assert r["self_verified"] <= r["self"] <= r["valid"]
        assert r["free_pass"] <= r["free_complete"]
        assert r["gather_correct"] <= r["gather_side"] <= r["matched"]
        assert r["solve_um"] <= 10000
        if m in ("original", "after"):
            assert r["closure_um"] == r["map_changed"] == r["moved"] == 0
        if m == "original":
            assert r["changed"] == 0
            if (t, "learned") in orig:
                v = orig[t, "learned"]
                assert all(
                    r[k] == v[k] for k in r.keys() & v.keys() if type(v[k]) is int
                )
            if (t, "closed") in earlier:
                v = earlier[t, "closed"]
                assert v["pinned_directed"] == r["free_pass"]
                assert all(
                    r[k] == v[k] for k in r.keys() & v.keys() if type(v[k]) is int
                )
        if t == "all":
            assert r["n"] == 388
            for k, v in r.items():
                if type(v) is int and not k.endswith(("_um", "_ppm")):
                    assert v == z["seen", m][k] + z["unseen", m][k]
                    assert v == sum(z[tag, m][k] for tag in ("modal", "other", "none"))
            for tag, col in (
                ("amount", "amount_designs"),
                ("type", "type_designs"),
                ("conflict", "conflict"),
            ):
                assert z[tag, m]["n"] == limits["all", "closed"][col]
        for k in ("n", "complete", "matched", "map_changed", "closure_um"):
            if m in ("original", "before") and not r["solver_failed"]:
                other = z[t, "after" if m == "original" else "both"]
                if not other["solver_failed"]:
                    assert r[k] == other[k]


def test_pairs():
    z = index("design_scalar_scores", "support", "method")
    for r in rows("design_scalar_pairs"):
        t, k = r["support"], r["metric"]
        a, b = z[t, r["method"]], z[t, r["control"]]
        n = r["n"]
        assert r["higher"] + r["lower"] + r["tied"] == n == a["n"] == b["n"]
        delta = a[k] - b[k]
        if k.endswith("_ppm"):
            assert abs(delta - r["ppm"]) <= 1
        else:
            assert round(delta * 1e6 / n) == r["ppm"]
        if r["p_ppm"] != "":
            assert r["higher"] - r["lower"] == delta


def test_timing():
    z = index("design_scalar_scores", "support", "method")
    cells = rows("design_scalar_cells")
    timing = index("design_scalar_timing", "support", "metric", "stage")
    for t, k, stage in timing:
        r = timing[t, k, stage]
        sub = [v for v in cells if v["support"] == t and v["metric"] == k]
        assert r["n"] == sum(x["n"] for x in sub)
        for m in ("original", "before", "after", "both"):
            assert z[t, m][k] == sum(x["n"] * x[m] for x in sub)

        def diff(x, mode=stage):
            a, b, c, d = [x[m] for m in ("original", "before", "after", "both")]
            return {
                "closure": b - a,
                "closure_given_solve": d - c,
                "solve": c - a,
                "solve_given_closure": d - b,
                "interaction": d - c - b + a,
            }[mode]

        assert sum(x["n"] * diff(x) for x in sub) == r["total"]
        assert sum(x["n"] for x in sub if diff(x) > 0) == r["positive"]
        assert sum(x["n"] for x in sub if diff(x) < 0) == r["negative"]


def test_mapping_changes():
    z = index("design_scalar_scores", "support", "method")
    for r in rows("design_scalar_trace"):
        t, m = r["support"], r["method"]
        a, b = z[t, "original"], z[t, m]
        assert r["gain_same"] <= r["win"]
        assert r["drop_same"] <= r["loss"]
        assert (
            r["win"] + r["new_valid"] - r["loss"] - r["new_failure"]
            == b["verified"] - a["verified"]
        )
        assert (
            r["address_only"] - r["method_only"]
            == z[t, "address"]["verified"] - b["verified"]
        )
        if r["same"] + r["more"] + r["fewer"] == a["valid"] == b["valid"]:
            assert r["net_over"] == b["free_over"] - a["free_over"]
