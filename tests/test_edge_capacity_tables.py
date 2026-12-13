"""Reconcile the public rematching and medoid totals with the frozen closure run."""

from tests.test_completed_tables import rows

GROUPS = {"all": 500, "unseen": 111}


def test_reassignment_limits():
    ref = {(r["support"], r["method"]): r for r in rows("closure_cross_closure")}
    capacity = rows("edge_capacity")
    kinds = rows("edge_availability")
    assert len(capacity) == 36 and len(kinds) == 20
    for g, n in GROUPS.items():
        for m, key in (("equal", "ee"), ("separate", "ss")):
            base = ref[g, key]
            stages = {
                r["stage"]: r for r in capacity if (r["support"], r["method"]) == (g, m)
            }
            counts = {
                r["kind"]: r for r in kinds if (r["support"], r["method"]) == (g, m)
            }
            assert len(stages) == 9 and len(counts) == 5
            total = counts.pop("all")
            assert sum(r["n"] for r in stages.values()) == n
            assert stages["rejected"]["n"] == base["generation_rejected"]
            assert stages["complete"]["n"] == base["complete"]
            reasons = ("panel", "edge", "inactive", "partner", "matched")
            for k in reasons:
                assert total[k] == sum(r[k] for r in counts.values())
            assert sum(total[k] for k in reasons) == sum(
                r["target"] for r in stages.values()
            )
            assert (
                total["matched"]
                == base["matched"]
                == sum(r["matched"] for r in stages.values())
            )
            assert total["inactive"] + total["partner"] == sum(
                r["added"] for r in stages.values()
            )
            for st, r in stages.items():
                assert r["matched"] + r["added"] == r["available"] <= r["target"]
                assert 0 <= r["cut"] <= r["within"] <= r["n"]
                if st.startswith("change_") or st == "complete":
                    assert r["available"] == r["target"]
                else:
                    assert r["within"] == 0


def test_path_replacement():
    original = {
        r["support"]: r for r in rows("closure_cross_closure") if r["method"] == "ss"
    }
    structure = rows("beam_medoid_structure")
    table = {(r["support"], r["method"]): r for r in rows("beam_medoid_scores")}
    assert len(structure) == 42 and len(table) == 4
    changes = rows("beam_medoid_moves")
    assert {r["support"] for r in changes} == GROUPS.keys()
    for r in changes:
        g = r["support"]
        a, b = table[g, "mean"], table[g, "neighbor"]
        assert all(a[k] == v for k, v in original[g].items() if k != "method")
        assert r["n"] == a["n"] == b["n"] == GROUPS[g]
        assert a["matched"] == r["shared"] + r["lost"]
        assert b["matched"] == r["shared"] + r["added"]
        assert r["shared"] + r["added"] + r["lost"] <= r["reference"]
        assert r["repaired"] + r["harmed"] <= r["shared"]
        for k in ("modal", "other"):
            assert b[k + "_hit"] - a[k + "_hit"] == r["added_" + k] - r["lost_" + k]
        hits = {(v["method"], v["metric"]): v for v in structure if v["support"] == g}
        for m in ("mean", "neighbor", "pair"):
            prev = r["n"]
            for k in (
                "valid",
                "both",
                "incidence",
                "sewn_order",
                "oriented",
                "collapsed",
                "exact",
            ):
                v = hits[m, k]
                assert v["hits"] == hits["mean", k]["hits"] + v["gains"] - v["losses"]
                assert v["hits"] <= prev
                prev = v["hits"]
                assert v["gains"] + v["losses"] <= v["changed"] <= v["n"]
                if m == "neighbor":
                    assert v["changed"] == r["changed"]
            if m != "pair":
                z = table[g, m]
                assert z["valid"] == hits[m, "valid"]["hits"]
                assert z["exact_verified"] <= prev
                assert z["verified"] <= z["strict"] <= min(z["complete"], z["t2"])
    diffs = rows("beam_medoid_contrasts")
    assert len(diffs) == 26
    for r in diffs:
        g, k = r["support"], r["metric"]
        delta = table[g, r["method"]][k] - table[g, r["control"]][k]
        assert r["higher"] + r["lower"] + r["tied"] == r["n"] == GROUPS[g]
        if k.endswith("_ppm"):
            assert abs(delta - r["ppm"]) <= 2
        else:
            assert abs(delta * 1e6 / r["n"] - r["ppm"]) <= 0.50001
            if k in ("complete", "verified", "exact_verified", "t2", "strict"):
                assert delta == r["higher"] - r["lower"]
