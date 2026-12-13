from tests.test_completed_tables import rows, table


def test_capacity():
    t = table("allocation_capacity", 30)
    previous = table("amount_transfer", 18)
    for (tag, m, _), r in t.items():
        orig = t[tag, "free", ""]
        assert all(
            orig[k] == r[k]
            for k in (
                "n",
                "valid",
                "matched",
                "complete",
                "predicted",
                "eligible",
                "roles",
                "nonmodal",
            )
        )
        assert r["joint_possible"] <= min(r["possible"], r["own_possible"])
        assert r["eligible"] == sum(
            r[k] for k in ("chord", "fixed", "coupling", "possible")
        )
        assert r["roles"] >= r["hits"] >= r["both"]
        assert r["complete"] >= r["reference_pass"] >= r["both_pass"]
        assert r["eligible"] >= r["eligible_pass"] >= r["eligible_both"]
        if m == "free":
            old = previous[tag, "own", ""]
            assert r["eligible"] == old["complete_variable"]
            assert r["hits"] == old["useful"]
            assert all(r[k] == old[k] for k in ("valid", "matched", "over", "complete"))


def test_allocations():
    t = table("allocations", 24)
    known = table("geometry_controls_500", 48)
    for (tag, m, _), r in t.items():
        assert r["valid"] + r["generation_rejected"] == r["n"]
        assert 0 <= r["active_change"] <= r["active"] <= r["valid"]
        assert r["end_um"] >= r["peak_um"]
        assert r["end_rms_um"] <= r["end_um"]
        assert r["pre_rms_um"] <= r["pre_um"]
        assert r["over_budget"] <= r["valid"]
        if m == "orthogonal":
            assert r["active_change"] == 0
            old = known[tag, "separate", ""]
            assert all(old[k] == r[k] for k in old if k != "method")
    for z in rows("allocation_pairs"):
        tag, k = z["support"], z["metric"]
        n = z["n"]
        a, b = [t[tag, z[h], ""] for h in ("method", "control")]
        assert n == z["higher"] + z["lower"] + z["tied"] == a["n"] == b["n"]
        diff = a[k] - b[k]
        if k.endswith("_ppm"):
            assert abs(z["ppm"] - diff) <= 1
        else:
            factor = 1000 if k.endswith("_um") else 1000000
            assert abs(z["ppm"] - diff * factor / n) <= 0.501
