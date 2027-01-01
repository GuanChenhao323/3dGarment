from tests.test_degree_forest_tables import records


def test_numeric_baselines_and_fixed_roles():
    plan = {(r["group"], r["method"]): r for r in records("incident_amounts_scores")}
    free = {
        (r["group"], r["arm"], r["method"]): r for r in records("incident_free_scores")
    }
    for r in records("contact_numbers_plans"):
        b = plan[r["group"], r["source"] + "_layout"]
        assert all(
            r[k] == b[k]
            for k in (
                "n",
                "kind",
                "side",
                "role_edits",
                "exact_kind",
                "exact_side",
                "designs",
            )
        )
        if r["arm"] == "original":
            assert all(r[k] == b[k] for k in r.keys() & b.keys())
        assert r["exact"] <= r["signed"] <= r["side"]
    for r in records("contact_numbers_drawings"):
        b = free[
            r["group"], r["source"], "named" if r["source"] == "geometry" else "emitted"
        ]
        assert r["designs"] == b["n"]
        assert all(
            r[k] == b[k]
            for k in (
                "target",
                "pred",
                "match",
                "kind",
                "side",
                "complete",
                "full_side",
                "rejected",
                "missing_ops",
                "no_match",
                "seam_equal",
            )
        )
        if r["arm"] == "original":
            assert all(r[k] == b[k] for k in (r.keys() & b.keys()) - {"arm"})
        assert r["three"] == r["seam_equal"] + r["ease"] + r["gather"]
        assert r["full_rule"] <= r["full_side"] <= r["complete"]


def test_joint_pairs_and_thresholds():
    allrows = records("contact_numbers_plans") + records("contact_numbers_drawings")
    score = {(r["group"], r["source"], r["arm"]): r for r in allrows}
    assert len(score) == len(allrows) == 60
    pairs = records("contact_numbers_pairs")
    assert len(pairs) == 192
    for r in pairs:
        g, s, k = r["group"], r["source"], r["metric"]
        z = score[g, s, "joint"]
        assert r["net"] == z[k] - score[g, s, r["control"]][k]
        assert r["delta_ppm"] == round(1e6 * r["net"] / z["designs"])
        if k in ("signed", "named", "exact", "full_rule"):
            assert r["net"] == r["gain"] - r["loss"]
    for r in records("contact_numbers_gate"):
        s = r["source"]
        z = score["all", s, "joint"]
        if s in ("program", "geometry"):
            passed = (
                r["original"] >= 2
                and min(r[a] for a in ("blind", "separate", "shift")) >= 1
            )
        else:
            passed = (
                r["original"] >= 5
                and z["exact"] >= score["all", s, "original"]["exact"]
                and r["novel"] > 0
                and bool(r["positive"])
            )
        assert r["expand"] == int(passed)
