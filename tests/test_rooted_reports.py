from plot_contour_audit import read


def test_blind_controls_match_original_and_reader_screen():
    earlier = {r["method"]: r for r in read("paired8_lookup_scores")}
    before = {
        (r["arm"], r["mode"]): r
        for r in read("rooted_scores")
        if r["cohort"] == "all" and r["kind_group"] == "all"
    }
    for r in read("rooted_execution"):
        a, m = r["arm"], r["method"]
        if m == "root":
            assert r["full_rule"] == before[a, "root"]["full_rule"]
            assert int(r["joint"]) <= min(int(r["full_rule"]), int(r["verified"]))
        else:
            old = earlier[a + "_" + m]
            for k in (
                "generation_rejected",
                "no_match",
                "t2",
                "verified",
                "joint",
                "harm",
                "repair",
                "t1_fail",
            ):
                assert r[k] == old[k]


def test_design_and_slot_attribution():
    targets = {
        (r["arm"], r["mode"]): r
        for r in read("rooted_scores")
        if r["cohort"] == "all" and r["kind_group"] == "all"
    }
    for r in read("rooted_switches"):
        assert int(r["root"]) - int(r["baseline"]) == int(r["gain"]) - int(r["loss"])
        if r["level"] == "all":
            assert r["root"] == targets[r["arm"], "root"][r["metric"]]
            assert r["baseline"] == targets[r["arm"], r["control"]][r["metric"]]
    for r in read("rooted_strata"):
        assert int(r["root"]) - int(r["baseline"]) == int(r["gain"]) - int(r["loss"])
        if r["subset"] == "all":
            assert r["root"] == targets[r["arm"], "root"]["full_rule"]
            assert r["baseline"] == targets[r["arm"], r["control"]]["full_rule"]


def test_paired_execution_effects():
    totals = {(r["arm"], r["method"]): r for r in read("rooted_execution")}
    for r in read("rooted_effects"):
        a, f = r["arm"], r["metric"]
        diff = int(totals[a, "root"][f]) - int(totals[a, r["control"]][f])
        if f.endswith("_ppm"):
            assert abs(diff / 10000 - float(r["points"])) <= 0.00011
        else:
            assert diff == int(r["higher"]) - int(r["lower"])
            assert diff / 5 == float(r["points"])
