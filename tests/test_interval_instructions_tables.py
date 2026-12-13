from tests.test_completed_tables import rows


def test_frozen_geometry_accounting():
    scores = rows("interval_instructions")
    t = {(v["support"], v["method"]): v for v in scores}
    assert len(scores) == len(t) == 10
    for g in ("all", "unseen"):
        base = next(
            r
            for r in rows("closure_cross_closure")
            if r["support"] == g and r["method"] == "es"
        )
        es = t[g, "es"]
        lookup = t[g, "lookup"]
        for m in ("es", "lookup", "interval", "categorical", "measured"):
            r = t[g, m]
            assert r["n"] == base["n"]
            assert (
                r["n_correct"]
                == r["plain_three"] + r["ease_three"] + r["gather_three"]
                <= base["matched"]
            )
            assert r["gather_three"] == r["other_three"] + r["modal_three"]
            assert (
                0
                <= r["joint_exact"]
                <= r["joint"]
                <= min(base["verified"], r["full_rule"])
            )
            assert r["joint_exact"] <= base["exact_verified"]
            assert r["full_rule"] <= r["full_side"] <= base["complete"]
            assert r["fixed_joint"] <= min(r["fixed_pass"], r["joint"])
            assert r["own_pass"] <= r["available"] <= base["valid"]
            assert r["fixed_bad"] >= base["valid"] - r["fixed_pass"]
            assert r["own_bad"] >= r["available"] - r["own_pass"]
            for k in ("other", "modal"):
                assert (
                    max(r[k + "_hit"], r[k + "_three"])
                    <= r["n_matched_" + k]
                    == es["n_matched_" + k]
                )
            assert (
                r["ease_three"] + r["ease_to_gather"]
                <= r["n_matched_ease"]
                == es["n_matched_ease"]
            )
        for k in (
            "n_gather",
            "other_hit",
            "modal_hit",
            "unmatched_gather",
            "gather_three",
            "ease_to_gather",
            "plain_to_gather",
        ):
            assert es[k] == lookup[k]
        assert es["n_ease"] == es["ease_three"] == 0
        for r in (es, lookup):
            assert r["own_bad"] == r["fixed_bad"] and r["own_pass"] == r["fixed_pass"]


def test_paired_instruction_deltas():
    tab = {(r["support"], r["method"]): r for r in rows("interval_instructions")}
    changes = rows("interval_instruction_contrasts")
    assert len(changes) == 88
    for r in changes:
        g, k = r["support"], r["metric"]
        assert r["method"] == "interval"
        assert r["n"] == r["higher"] + r["lower"] + r["tied"]
        delta = tab[g, r["method"]][k] - tab[g, r["control"]][k]
        assert abs(r["ppm"] - 1e6 * delta / r["n"]) <= 0.500001
        if k in ("full_rule", "joint", "fixed_pass", "fixed_joint"):
            assert delta == r["higher"] - r["lower"]
