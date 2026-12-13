from tests.test_completed_tables import rows


def test_anchor_accounting():
    values = rows("closure_anchor_moves")
    t = {(r["support"], r["kind"], r["method"], r["base"]): r for r in values}
    assert len(t) == len(values) == 80
    scores = {(r["support"], r["method"]): r for r in rows("geometry_controls_500")}
    for (g, k, m, b), r in t.items():
        assert r["before"] - r["fixed"] + r["harmed"] == r["after"]
        assert 0 <= r["fixed"] <= r["before"] <= r["matched"]
        assert 0 <= r["harmed"] <= r["after"] <= r["matched"]
        assert r["improved"] + r["worse"] <= r["eligible"] <= r["n"]
        if k == "all":
            for field in ("matched", "fixed", "harmed", "before", "after"):
                assert r[field] == sum(
                    t[g, z, m, b][field]
                    for z in ("seam_equal", "ease", "modal", "nonmodal")
                )
            if (m, b) == ("ss", "ee"):
                for policy, field in (("separate", "after"), ("equal", "before")):
                    x = scores["total" if g == "all" else g, policy]
                    assert r[field] == x["pinned_over"]
                    assert r["matched"] == x["pinned"]
        assert t[g, k, "es", "ee"]["after"] == t[g, k, "ss", "es"]["before"]
        assert t[g, k, "ss", "se"]["before"] == t[g, k, "se", "ee"]["after"]
