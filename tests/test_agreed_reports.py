from plot_contour_audit import read


def test_summaries_use_consistent_targets_and_deltas():
    baseline = {(r["method"], r["group"]): r for r in read("shared_seams")}
    local = {(r["method"], r["group"]): r for r in read("agreed_local")}
    for k, v in local.items():
        if k[0] != "X":
            assert v == baseline[k]
    for r in read("agreed_pairs"):
        key = r["group"]
        assert (
            int(r["gain"]) - int(r["loss"])
            == int(r["delta"])
            == int(local["X", key]["pass"]) - int(local[r["control"], key]["pass"])
        )
    for r in read("agreed_uncertainty"):
        key = r["group"]
        assert int(r["net"]) == int(local[r["first"], key]["pass"]) - int(
            local[r["second"], key]["pass"]
        )


def test_pair_assignment_losses_reconcile():
    events = {
        r["winner"]: r
        for r in read("agreed_transitions")
        if r["group"] == "seam_equal" and r["subset"] == "all"
    }
    for r in read("agreed_rematching"):
        assert int(r["panel"]) + int(r["edge"]) == int(r["n"])
        if r["winner"] != "all":
            assert r["n"] == events[r["winner"]]["mapping"]
        assert (
            0
            <= int(r["ties"])
            <= int(r["within_01"])
            <= int(r["within_1"])
            <= int(r["panel"])
        )
