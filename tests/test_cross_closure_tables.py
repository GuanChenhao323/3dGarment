from tests.test_completed_tables import rows


def test_cross_controls():
    base = {(r["support"], r["method"]): r for r in rows("geometry_controls_500")}
    seq = rows("closure_cross_closure")
    t = {(r["support"], r["method"]): r for r in seq}
    assert len(t) == len(seq) == 12
    for (g, m), r in t.items():
        if m in ("ee", "ss"):
            a = base["total" if g == "all" else g, "equal" if m == "ee" else "separate"]
            assert all(
                a[k] == v for k, v in r.items() if k not in ("method", "support")
            )
        assert r["n"] == sum(
            r[k]
            for k in (
                "valid",
                "generation_rejected",
                "relation_rejected",
                "solver_failed",
            )
        )
        assert r["verified"] <= r["strict"] <= min(r["t2"], r["complete"])
        assert r["exact_verified"] <= r["verified"] <= r["directed"]
        for key in ("valid", "complete", "matched", "generation_rejected"):
            assert r[key] == t[g, m[0] * 2][key]
    tests = rows("closure_cross_contrasts")
    assert len(tests) == 128
    for r in tests:
        g, k, n = r["support"], r["metric"], r["n"]
        assert r["higher"] + r["lower"] + r["tied"] == n
        if r["method"] == "interaction":
            delta = t[g, "ss"][k] - t[g, "se"][k] - t[g, "es"][k] + t[g, "ee"][k]
        else:
            delta = t[g, r["method"]][k] - t[g, r["control"]][k]
            if k not in ("over", "iou_ppm", "f1_ppm"):
                assert delta == r["higher"] - r["lower"]
        if k.endswith("_ppm"):
            assert abs(delta - r["ppm"]) <= 2
        else:
            assert abs(delta * 1e6 / n - r["ppm"]) <= 0.50001


def test_feasibility_and_limits():
    metrics = {(r["support"], r["method"]): r for r in rows("closure_cross_closure")}
    motion = {(r["support"], r["pair"], r["metric"]): r for r in rows("closure_motion")}
    capacity = rows("closure_cross_capacity")
    assert len(capacity) == 4
    for r in capacity:
        g = r["support"]
        start = r["start"][0]
        assert (
            0 <= r["cut"] <= r["within"] <= r["finite"] <= r["complete"] <= r["drawn"]
        )
        assert r["both_within"] <= min(r["within"], r["both_complete"])
        for k in "esd":
            arm = metrics[g, start + k]
            assert r["complete"] == arm["complete"]
            assert arm["directed"] <= r["within"]
        m = motion[g, "equal_separate", "coordinate"]
        assert (r["above10"], r["max_shift_um"]) == (m["above10"], m["max_um"])
