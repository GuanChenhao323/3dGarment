from tests.test_completed_tables import rows


def indexed(name):
    seq = rows(name)
    d = {(r["support"], r["method"]): r for r in seq}
    assert len(seq) == len(d)
    return d


def test_coverage_and_selection():
    t = indexed("connected_screen")
    ranks = indexed("screened_proposals")
    solutions = indexed("screened_closure")
    original = indexed("connected_closure")
    assert (len(t), len(ranks), len(solutions)) == (15, 9, 18)
    for g, n in (("all", 500), ("unseen", 111), ("runs", 63)):
        assert t[g, "mask"]["paths"] == t[g, "novel"]["paths"]
        assert t[g, "mask"]["pairs"] == t[g, "novel"]["pairs"]
        for m in ("plain", "novel", "mask"):
            z = t[g, m]
            a = ranks[g, m]
            assert z["n"] == a["n"] == n
            assert (
                z["merged_exact"] - t[g, "serial"]["merged_exact"]
                == z["gain_exact"] - z["loss_exact"]
            )
            assert z["visited"] <= z["pairs"]
            assert z["merged_exact"] == a["pool"] >= a["eight"] >= a["first"]
            for policy in ("native_", "order_"):
                s = solutions[g, policy + m]
                if m == "plain":
                    assert s["changed"] == 0
                    assert all(s[k] == v for k, v in original[g, policy + m].items())
                if policy == "native_":
                    assert s["exact"] == a["first"]
                assert s["exact_verified"] <= s["exact"] <= a["pool"]
                assert s["verified"] <= s["strict"] <= s["t2"]
                assert (
                    sum(
                        s[k]
                        for k in (
                            "valid",
                            "generation_rejected",
                            "relation_rejected",
                            "solver_failed",
                        )
                    )
                    == n
                )
    for r in rows("screened_moves"):
        a, b = [solutions[r["support"], r[k]] for k in ("method", "base")]
        key = r["metric"]
        assert r["gain"] - r["loss"] == r["delta"] == a[key] - b[key]
    for h in rows("screened_hits"):
        assert h["n"] == t["unseen", h["method"]]["exact"]
        assert (
            h["verified"]
            == h["exact_verified"]
            <= h["complete"]
            <= h["raw_valid"]
            <= h["n"]
        )


def test_fallback_and_concentration():
    f = indexed("connected_fallback")
    for (g, m), r in indexed("connected_closure").items():
        if g != "all":
            continue
        a, b = f["drawn", m], f["rejected", m]
        for k in ("n", "exact", "complete", "valid", "verified", "t2"):
            assert a[k] + b[k] == r[k]
        for k in ("iou_ppm", "f1_ppm"):
            assert abs((a[k] * a["n"] + b[k] * b["n"]) / r["n"] - r[k]) <= 1
    t = indexed("closure_concentration")
    for (g, m), r in t.items():
        assert r["verified"] - t[g, "equal"]["verified"] == r["gain"] - r["loss"]
        assert r["gain_graphs"] <= r["graphs"] <= r["n"]
        if g == "all":
            for k in ("n", "gain", "loss", "verified", "donor", "nonmodal_hit"):
                assert r[k] == sum(
                    t[group, m][k] for group in ("gained", "lost", "both", "neither")
                )
