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


def test_structural_agreement_strata():
    roles = rows("closure_roles")
    assert len(roles) == 32
    for row in rows("closure_anchor_moves"):
        if (row["method"], row["base"]) != ("ss", "ee") or row["kind"] == "all":
            continue
        cell = [
            r
            for r in roles
            if r["kind"] == row["kind"] and r["support"] == row["support"]
        ]
        assert {r["role"] for r in cell} == {"agreed", "one", "alone", "plain"}
        for key in ("matched", "fixed", "harmed"):
            assert sum(r[key] for r in cell) == row[key]
        for r in cell:
            assert r["fixed_donor"] <= min(r["fixed"], r["donor"])
            assert r["harm_at_closure"] <= r["harmed"]
            assert r["harm_with_es"] <= r["harmed"]
            assert r["harm_with_se"] <= r["harmed"]
            if r["role"] == "plain":
                assert r["donor"] == 0


def test_initial_address_stability():
    seq = rows("closure_addresses")
    roles = rows("closure_roles")
    assert len(seq) == 32
    for g in ("all", "unseen"):
        for k in ("seam_equal", "ease", "modal", "nonmodal"):
            a, b = [
                [r for r in values if (r["support"], r["kind"]) == (g, k)]
                for values in (seq, roles)
            ]
            assert {r["address"] for r in a} == {
                "stable_complete",
                "stable_partial",
                "changed_complete",
                "changed_partial",
            }
            for field in ("matched", "fixed", "harmed", "fixed_donor"):
                assert sum(r[field] for r in a) == sum(r[field] for r in b)
            assert sum(r["harm_agreed"] for r in a) == sum(
                r["harmed"] for r in b if r["role"] == "agreed"
            )
            for r in a:
                assert r["fixed"] + r["harmed"] <= r["matched"]
                assert r["fixed_donor"] <= r["fixed"]
                assert r["harm_agreed"] <= r["harmed"]
