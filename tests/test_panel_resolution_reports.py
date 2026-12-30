from tests.test_plan_evidence_tables import read


def test_sampling_on_selected_changes():
    tab = {(r["metric"], r["sampling"]): r for r in read("panel_phase_check")}
    assert len(tab) == 16
    for (k, _), r in tab.items():
        ref = tab[k, "official"]
        assert r["n"] == 8 and r["gain"] - r["loss"] == r["swap"] - r["point"]
        for m in ("gain", "loss"):
            assert r["all_" + m] == ref["all_" + m]
            assert r["all_" + m] <= r["kept_" + m] <= min(r[m], ref[m])
    for k in ("joint", "complete"):
        (z,) = [
            r
            for r in read("panel_swap_outcome_pairs")
            if (r["group"], r["arm"], r["control"], r["metric"])
            == ("all", "swap", "point", k)
        ]
        a = tab[k, "official"]
        assert (a["gain"], a["loss"]) == (z["higher"], z["lower"])


def test_all_500_joint_checks_and_subgroups():
    old = {
        (r["group"], r["arm"]): r
        for r in read("panel_swap_outcomes")
        if r["stage"] == "final"
    }
    tab = {(r["group"], r["arm"]): r for r in read("panel_resolution")}
    assert set(old) == set(tab) and len(tab) == 9
    for key, r in tab.items():
        src = old[key]
        assert (
            r["n"]
            == src["n"]
            == sum(r[k] for k in ("cut", "own", "count", "reuse", "replay"))
        )
        assert r["cut"] == src["t1_fail"]
        assert r["official"] == src["joint"] == r["both"] + r["loss"]
        assert r["one_mm"] == r["both"] + r["gain"]
        assert r["one_mm"] + r["loss"] <= r["reuse"] + r["replay"]
    old_pairs = {
        (r["group"], r["arm"], r["control"]): r
        for r in read("panel_swap_outcome_pairs")
        if r["metric"] == "joint"
    }
    pairs = read("panel_resolution_pairs")
    assert len(pairs) == 27
    for z in pairs:
        g, a, b, k = z["group"], z["arm"], z["control"], z["metric"]
        u, v = tab[g, a], tab[g, b]
        assert z["higher"] - z["lower"] == u[k] - v[k]
        assert z["delta"] == round(1e6 * (u[k] - v[k]) / u["n"])
        ref = old_pairs[g, a, b]
        if k == "official":
            assert all(
                z[col] == ref[col]
                for col in ("higher", "lower", "delta", "lo", "hi", "groups")
            )
        assert z["kept_gain"] <= min(z["higher"], ref["higher"])
        assert z["kept_loss"] <= min(z["lower"], ref["lower"])
