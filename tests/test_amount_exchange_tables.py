"""Reconcile standalone public summaries with the previous independent audit."""

from tests.test_completed_tables import rows, table


def test_amount_matches():
    a = table("amount_transfer", 18)
    b = table("action_lookup_amounts", 72)
    c = table("action_lookup", 36)
    for (tag, m, _), r in a.items():
        base = b[tag, "separate", "variable"]
        frozen = c[tag, "separate", ""]
        assert r["variable"] == base["matched"]
        assert r["reference"] == base["reference"]
        assert r["roles"] == base["role"]
        assert r["complete_variable"] == base["complete"]
        assert r["complete_variable"] >= r["complete_miss"] + r["verified_variable"]
        assert r["request"] <= r["roles"]
        assert r["useful"] <= min(r["roles"], r["passed"])
        assert (
            r["verified"]
            <= r["cut_directed"]
            <= r["directed"]
            <= r["complete"]
            <= r["valid"]
        )
        assert all(r[k] == frozen[k] for k in ("n", "valid", "matched", "complete"))
        if m == "assisted":
            assert r["error_um"] == 0 and r["request"] == r["roles"]
        if m == "own":
            assert all(
                r[k] == frozen[k] for k in ("over", "fixed", "harmed", "verified")
            )
            assert (
                r["request"] == base["within"] and r["useful"] == base["directed_pass"]
            )
            assert r["passed"] == base["passed"]
    for row in rows("amount_transfer_pairs"):
        tag, k = row["support"], row["metric"]
        assert row["sum"] == a[tag, "own", ""][k] - a[tag, row["control"], ""][k]
        assert row["higher"] + row["lower"] <= row["n"]


def test_exchange():
    a = table("amount_transfer", 18)["total", "own", ""]
    test = rows("amount_transfer_randomization")
    assert len(test) == 7
    for z in test:
        assert z["observed"] == a[z["metric"]]
        assert z["n"] >= z["repeated"] >= z["changing"] >= 2 * z["changing_groups"]
        assert z["roles"] >= z["changing_roles"]
        assert z["variable"] >= z["changing_variable"] >= z["changing_roles"]
        assert 0 < z["p_ppm"] <= 1000000
    bounds = {v["scope"]: v for v in rows("amount_transfer_bounds")}
    for r in bounds.values():
        assert r["eligible"] == a["complete_variable"]
        assert (
            r["eligible"]
            >= r["feasible"]
            >= r["within_50"]
            >= r["within_10"]
            >= r["within_5"]
        )
    for j in (5, 10, 15, 20, 30, 50):
        assert bounds["all"][f"within_{j}"] <= bounds["variable"][f"within_{j}"]


def test_geometry_partition():
    geometry = table("amount_transfer_geometry", 12)
    amounts = table("amount_transfer", 18)
    for (tag, m, _), v in geometry.items():
        assert v["roles"] == amounts[tag, m, ""]["roles"]
        assert v["matched_variable"] == amounts[tag, m, ""]["variable"]
        assert v["roles"] == sum(
            v[k] for k in ("impossible", "pred_only_fail", "incompatible", "compatible")
        )
        assert v["short"] <= v["impossible"]
        for k in ("all_", "variable_"):
            assert v[k + "complete"] == sum(
                v[k + j] for j in ("chord", "direction", "shared", "feasible")
            )
            assert v[k + "lines"] <= v[k + "chord"]
            assert v[k + "line_pairs"] <= v[k + "chord_pairs"] <= v[k + "fixed_pairs"]
    for r in rows("amount_transfer_bounds"):
        assert r["within_10"] == geometry["total", "own", ""][r["scope"] + "_feasible"]
