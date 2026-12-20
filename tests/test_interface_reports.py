from plot_contour_audit import read


def test_previous_rules_reproduced_and_denominators_consistent():
    old = {(r["support"], r["method"]): r for r in read("gather_order_scores")}
    idx = {(r["subset"], r["method"], r["level"]): r for r in read("interface_scores")}
    for (sub, m), r in old.items():
        now = idx[sub, m, "all"]
        for k in ("correct", "n", "full_rule", "mae_um", "other_um"):
            assert now[k] == r[k]
        assert now["hits"] == r["other"]
    for (sub, m, l), r in idx.items():
        if l == "all":
            for k in ("hits", "directed_other", "groups", "supported", "success"):
                assert int(r[k]) == sum(
                    int(idx[sub, m, q][k]) for q in ("single", "multi")
                )
    for r in read("interface_coverage"):
        assert (
            int(r["old_full"])
            <= int(r["union_full"])
            <= int(r["perfect_full"])
            <= int(r["complete"])
        )
    for p in read("interface_effects"):
        sub, k = {
            "other": ("all", "hits"),
            "all_success": ("all", "success"),
            "full_rule": ("all", "full_rule"),
            "nonmodal_full": ("nonmodal", "full_rule"),
        }[p["metric"]]
        assert int(p["delta"]) == int(idx[sub, "shared", "all"][k]) - int(
            idx[sub, p["vs"], "all"][k]
        )
