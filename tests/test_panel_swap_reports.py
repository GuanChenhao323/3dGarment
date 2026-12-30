from tests.test_plan_evidence_tables import read


def test_raw_match_and_gate():
    t = {(r["group"], r["arm"]): r for r in read("panel_swap_screen")}
    old = {
        r["group"]: r
        for r in read("corner_scores")
        if (r["stage"], r["arm"]) == ("raw", "coupled_image")
    }
    gates = read("panel_swap_gate")
    assert len(gates) == 3 and len(t) == 9
    for (g, k), r in t.items():
        assert (
            r["n"] == old[g]["n"]
            and 0 <= r["full_rule"] <= r["complete"] <= r["valid"] <= r["n"]
        )
        if k == "coupled":
            assert all(old[g][m] == v for m, v in r.items() if m != "arm")
    for r in gates:
        a, b = t["all", r["arm"]], t["all", r["control"]]
        assert r["gain"] == int(a["complete"] - b["complete"] >= 5)
        assert r["cuts"] == int(a["t1_fail"] <= b["t1_fail"])
        assert r["fidelity"] == int(
            min(a[m] - b[m] for m in ("iou_ppm_sum", "f1_ppm_sum")) >= -1000000
        )
        assert r["expand"] == r["gain"] * r["cuts"] * r["fidelity"]


def test_initial_and_final_match_the_same_inputs():
    raw = {(r["group"], r["arm"]): r for r in read("panel_swap_screen")}
    old = {
        (r["group"], r["stage"]): r
        for r in read("corner_scores")
        if r["arm"] == "coupled_image"
    }
    tab = {(r["group"], r["arm"], r["stage"]): r for r in read("panel_swap_outcomes")}
    assert any(r["expand"] for r in read("panel_swap_gate")) and len(tab) == 18
    for (g, k, s), r in tab.items():
        assert (
            r["n"]
            == raw[g, k]["n"]
            == r["generation_rejected"]
            + r["relation_rejected"]
            + r["solver_failed"]
            + r["valid"]
        )
        assert r["joint"] <= min(r["full_rule"], r["verified"], r["self_pass"])
        assert r["verified"] <= min(r["strict"], r["complete"])
        assert r["peak_um"] <= (10000 if s == "final" else 0)
        if s == "raw":
            assert all(r[m] == v for m, v in raw[g, k].items())
        elif r["valid"] == r["n"]:
            assert r["over"] == raw[g, k]["over"] - r["fixed"] + r["harmed"]
        if k == "coupled":
            assert all(
                old[g, s][m] == v
                for m, v in r.items()
                if m not in ("arm", "mean_initial_shift_um", "max_initial_shift_um")
            )
    for name, stage, size in (
        ("panel_swap_pairs", "raw", 72),
        ("panel_swap_outcome_pairs", "final", 126),
    ):
        pairs = read(name)
        assert len(pairs) == size
        for z in pairs:
            g, k = z["group"], z["metric"]
            a, b = tab[g, z["arm"], stage], tab[g, z["control"], stage]
            if k in (
                "joint",
                "verified",
                "self_pass",
                "t2",
                "complete",
                "t1_fail",
                "full_rule",
                "valid",
            ):
                assert z["higher"] - z["lower"] == a[k] - b[k]
            if k.endswith("_ppm"):
                assert (
                    abs(z["delta"] - (a[k + "_sum"] - b[k + "_sum"]) / a["n"])
                    <= 0.50001
                )
            else:
                assert z["delta"] == round(1e6 * (a[k] - b[k]) / a["n"])


def test_trace_and_distance_control():
    t = {
        (r["arm"], r["control"]): r
        for r in read("panel_swap_pairs")
        if r["group"] == "all" and r["metric"] == "complete"
    }
    trace = read("panel_swap_trace")
    assert len(trace) == 6
    for r in trace:
        assert (
            r["n"]
            == t[r["arm"], r["control"]]["higher" if r["event"] == "gain" else "lower"]
        )
        assert r["n"] == sum(
            r[k]
            for k in ("panel_only", "edge_only", "either", "both_needed", "rejected")
        )
        assert (
            0
            <= r["eligible_agree"]
            <= r["agree"]
            <= min(r["win"], r["loss"])
            <= r["swaps"]
            <= r["n"]
        )
    costs = read("panel_distance_costs")
    assert len(costs) == 18
    for r in costs:
        seq = [z for z in trace if (r["arm"], r["control"]) == (z["arm"], z["control"])]
        assert r["n"] == sum(z["swaps"] for z in seq)
        assert r["reverse"] <= min(r["win"], r["loss"]) <= r["n"]
        if r["method"] == "support":
            assert r["reverse"] == sum(z["agree"] for z in seq)
        if r["method"] == "reference":
            assert r["reverse"] + r["tie"] == r["n"]
    links = read("panel_distance_transfer")
    assert len(links) == 12
    for r in read("panel_swap_outcome_pairs"):
        if r["group"] != "all" or r["metric"] != "joint":
            continue
        key = r["arm"], r["control"]
        seq = {z["initial"]: z for z in links if (z["arm"], z["control"]) == key}
        assert sum(v["n"] for v in seq.values()) == 500
        assert (
            seq["gain"]["n"] == t[key]["higher"] and seq["loss"]["n"] == t[key]["lower"]
        )
        assert sum(v["gain"] for v in seq.values()) == r["higher"]
        assert sum(v["loss"] for v in seq.values()) == r["lower"]
        for v in seq.values():
            assert v["n"] == sum(v[k] for k in ("gain", "loss", "neither", "both"))
            assert v["gain_coupled"] <= v["gain"]
