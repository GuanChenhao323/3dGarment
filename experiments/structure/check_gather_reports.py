"""Compare answered drawings with the archived controls, including losses and fidelity."""

from tests.test_degree_forest_tables import records


def check_controls_denominators_and_geometry_budget():
    control = {
        (r["group"], r["arm"], r["stage"]): r
        for r in records("conditioned_count_scores")
    }
    scores = records("one_gather_draw_scores")
    t = {(r["reader"], r["group"], r["arm"], r["stage"]): r for r in scores}
    assert len(t) == len(scores) == 72
    for (k, g, a, s), r in t.items():
        h = control[g, a, s]
        assert r["n"] == h["n"]
        assert (
            r["valid"]
            + sum(
                r[f]
                for f in ("solver_failed", "generation_rejected", "relation_rejected")
            )
            == r["n"]
        )
        assert 0 <= r["peak_um"] <= (10000 if s == "final" else 0)
        assert r["joint"] <= min(r["full_rule"], r["self_pass"], r["verified"])
        if a in ("hh", "mode", "equal"):
            assert r == {"reader": k, **h}
        if a in ("ha", "ah"):
            b = t[k, g, "hh" if a == "ha" else "aa", s]
            for m in ("complete", "matched", "max_initial_shift_um"):
                assert r[m] == b[m]
            if s == "raw":
                for m in ("iou_ppm_sum", "f1_ppm_sum", "verified", "t2", "t1_fail"):
                    assert r[m] == b[m]
    pairs = records("one_gather_draw_pairs")
    assert len(pairs) == 2 * 3 * 6 * 11
    for r in pairs:
        if r["metric"] in ("cd_um", "iou_ppm", "f1_ppm"):
            continue
        a, b = [t[r["reader"], r["group"], r[f], "final"] for f in ("arm", "control")]
        diff = a[r["metric"]] - b[r["metric"]]
        assert r["higher"] - r["lower"] == diff
        assert abs(r["delta"] - 1e6 * diff / a["n"]) <= 0.51


def check_split_and_decisions():
    scores = {
        (r["reader"], r["arm"]): r
        for r in records("one_gather_draw_scores")
        if r["group"] == "all" and r["stage"] == "final"
    }
    maps = records("one_gather_draw_maps")
    pairs = records("one_gather_draw_pairs")
    changes = records("one_gather_draw_changes")
    decisions = records("one_gather_draw_decision")
    assert len(changes) == 8 and len(decisions) == 4
    for r in decisions:
        k, a = r["reader"], r["arm"]
        hh = scores[k, "hh"]
        z = scores[k, a]
        seq = [p for p in changes if p["reader"] == k and p["arm"] == a]
        assert sum(p["n"] for p in seq) == 500
        assert sum(p["gains"] - p["losses"] for p in seq) == z["joint"] - hh["joint"]
        assert (
            sum(p["new_cut_failures"] - p["cut_repairs"] for p in seq)
            == z["t1_fail"] - hh["t1_fail"]
        )
        assert all(0 <= p["gains_preserving_both"] <= p["gains"] for p in seq)
        assert (
            sum(
                p["instructions_changed"]
                for p in maps
                if p["reader"] == k and p["group"] == "all"
            )
            == 154
        )
        (j,) = [
            p
            for p in pairs
            if p["reader"] == k
            and p["group"] == "all"
            and p["arm"] == a
            and p["control"] == "hh"
            and p["metric"] == "joint"
        ]
        assert j["groups"] == 325
        assert r["paired"] == int(j["lo"] > 0)
        assert r["recommend"] == int(
            j["lo"] > 0
            and z["verified"] >= hh["verified"]
            and z["t2"] >= hh["t2"]
            and z["t1_fail"] <= hh["t1_fail"]
            and all(hh[m] - z[m] <= 1000000 for m in ("iou_ppm_sum", "f1_ppm_sum"))
        )


def check_named_and_drawn_transitions_are_paired():
    trace = records("one_gather_trace")
    orig = {r["method"]: r for r in records("one_gather_scores") if r["group"] == "all"}
    changed = records("one_gather_draw_changes")
    total = {
        (r["reader"], r["arm"]): r
        for r in records("one_gather_draw_scores")
        if r["group"] == "all" and r["stage"] == "final"
    }
    for k in ("all", "tied"):
        for a in ("aa", "ha"):
            rows = [r for r in trace if r["reader"] == k and r["arm"] == a]
            assert sum(r["n"] for r in rows) == 500
            assert sum(r["answered"] for r in rows) == orig[k]["answered"]
            assert (
                sum(r["n"] for r in rows if r["named_change"] in ("gain", "both"))
                == orig[k]["named"]
            )
            assert (
                sum(r["n"] for r in rows if r["named_change"] in ("loss", "both"))
                == orig["height"]["named"]
            )
            assert sum(r["joint"] for r in rows) == total[k, a]["joint"]
            assert sum(r["old_joint"] for r in rows) == total[k, "hh"]["joint"]
            for r in rows:
                assert (
                    sum(
                        r[f]
                        for f in (
                            "invalid",
                            "incomplete",
                            "incorrect",
                            "unverified",
                            "own",
                            "joint",
                        )
                    )
                    == r["n"]
                )
                assert r["joint"] - r["old_joint"] == r["gain"] - r["loss"]
                assert (
                    r["stable_gain"] <= r["gain"] and r["preserved_gain"] <= r["gain"]
                )
            for m, n in (
                ("gain", "gains"),
                ("loss", "losses"),
                ("preserved_gain", "gains_preserving_both"),
                ("new_cut", "new_cut_failures"),
            ):
                assert sum(r[m] for r in rows) == sum(
                    r[n] for r in changed if r["reader"] == k and r["arm"] == a
                )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Checks require assertions")
    check_controls_denominators_and_geometry_budget()
    check_split_and_decisions()
    check_named_and_drawn_transitions_are_paired()
