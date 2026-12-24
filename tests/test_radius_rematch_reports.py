from paper.plot_closure_transfer import read


def test_wide_rematch_uses_original_match_and_frozen_steps():
    t = {(r["group"], r["arm"]): r for r in read("radius_rematch")}
    earlier = {(r["group"], r["arm"]): r for r in read("timing_rematch")}
    fixed = {(r["group"], r["arm"]): r for r in read("timing_radius")}
    assert len(t) == 15
    for key, v in t.items():
        if key in earlier:
            assert v == earlier[key]
        if key in fixed:
            assert all(
                v[k] == fixed[key][f]
                for k, f in (
                    ("t1_fail", "cut"),
                    ("self_pass", "length"),
                    ("ready", "ready"),
                )
            )
        if key[1] == "wide":
            for m in ("complete", "full_rule"):
                assert v[m] == t[key[0], "late"][m]
    for r in read("radius_rematch_pairs"):
        a, b = [t[r["group"], r[arm]] for arm in ("a", "b")]
        for k in (
            "complete",
            "verified",
            "signed_verified",
            "signed_joint",
            "ready",
            "t2",
        ):
            assert int(a[k]) - int(b[k]) == int(r[k + "_gain"]) - int(r[k + "_loss"])
    for r in read("radius_rematch_cross"):
        a, b = [t[r["group"], arm] for arm in ("full", "wide")]
        assert sum(int(r[f"full{i}_wide{j}"]) for i in (0, 1) for j in (0, 1)) == int(
            r["n"]
        )
        assert int(r["full1_wide1"]) + int(r["full1_wide0"]) == int(a[r["metric"]])
        assert int(r["full1_wide1"]) + int(r["full0_wide1"]) == int(b[r["metric"]])
