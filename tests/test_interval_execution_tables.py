from tests.test_completed_tables import rows


def test_projected_intervals():
    old = {(v["support"], v["method"]): v for v in rows("closure_cross_closure")}
    labels = {(v["support"], v["method"]): v for v in rows("interval_instructions")}
    seq = rows("interval_execution")
    table = {(r["support"], r["method"]): r for r in seq}
    assert len(table) == len(seq) == 10
    for key, r in table.items():
        assert r["n"] == sum(
            r[k]
            for k in (
                "valid",
                "generation_rejected",
                "relation_rejected",
                "solver_failed",
            )
        )
        assert r["joint_exact"] <= min(r["joint"], r["exact_verified"])
        assert r["joint"] <= min(r["verified"], r["full_rule"])
        assert r["verified"] <= r["strict"] <= min(r["complete"], r["t2"])
        if key in old:
            assert all(r[k] == v for k, v in old[key].items())
        if key in labels:
            for k in (
                "full_rule",
                "full_side",
                "n_correct",
                "plain_three",
                "ease_three",
                "gather_three",
                "other_three",
                "modal_three",
                "plain_to_gather",
                "ease_to_gather",
                "gather_to_ease",
                "unmatched_gather",
                "n_ease",
                "n_gather",
                "n_matched_ease",
                "n_matched_modal",
                "n_matched_other",
            ):
                assert r[k] == labels[key][k]
            assert r["valid"] == labels[key]["available"]
    diffs = rows("interval_execution_contrasts")
    assert len(diffs) == 160
    for r in diffs:
        g, k = r["support"], r["metric"]
        delta = table[g, r["method"]][k] - table[g, r["control"]][k]
        assert r["higher"] + r["lower"] + r["tied"] == r["n"]
        if k.endswith("_ppm"):
            assert abs(delta - r["ppm"]) <= 2
        else:
            assert abs(delta * 1e6 / r["n"] - r["ppm"]) <= 0.50001
            if k in ("joint", "verified", "t2", "strict", "joint_exact", "full_rule"):
                assert delta == r["higher"] - r["lower"]
