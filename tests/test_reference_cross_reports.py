from paper.plot_closure_transfer import read


def test_geometry_and_operation_changes_are_isolated():
    t = {(r["group"], r["mode"]): r for r in read("reference_cross")}
    assert len(t) == 28 and t["all", "native"]["seams"] == "14266"
    for (group, k), r in t.items():
        assert sum(
            int(r[j]) for j in ("only_cut", "only_length", "both", "pass")
        ) == int(r["n"])
        assert int(r["broken"]) == sum(
            int(r[j]) for j in ("seam_equal", "ease", "gather")
        )
        assert int(r["over"]) == int(r["only_length"]) + int(r["both"])
        assert int(r["cut"]) == int(r["only_cut"]) + int(r["both"])
        assert int(r["pass"]) - int(t[group, "native"]["pass"]) == int(
            r["gained"]
        ) - int(r["lost"])
        assert int(r["broken"]) - int(t[group, "native"]["broken"]) == int(
            r["lost_seams"]
        ) - int(r["gained_seams"])
        endpoint = "encoded" if k in ("geometry", "encoded") else "native"
        assert all(r[j] == t[group, endpoint][j] for j in ("cut", "seam_equal"))


def test_encoded_matches_direct_copy():
    t = {r["group"]: r for r in read("reference_cross") if r["mode"] == "encoded"}
    for r in read("boundary_swaps"):
        if r["mode"] == "copy":
            g = t["exact" if r["group"] == "all" else r["group"]]
            assert (r["n"], r["ready"], r["cut_fail"]) == (g["n"], g["pass"], g["cut"])
    assert int(t["all"]["copy_checks"]) == 177 + 6 + 9
    assert t["all"]["copy_disagree"] == "0"
