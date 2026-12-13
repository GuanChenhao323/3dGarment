"""Verify paired effects against all reference labels and the unmodified geometry baseline."""

from tests.test_completed_tables import rows


def test_ease_completion():
    data = rows("added_ease")
    table = {(r["support"], r["method"], r["mode"]): r for r in data}
    assert len(table) == len(data) == 32
    old = {
        (r["support"], r["method"]): r
        for r in rows("rule_recovery")
        if r["subset"] == "all" and r["map"] == "own"
    }
    for (s, m, k), r in table.items():
        a, b, c = [table[s, m, v] for v in ("original", "attach", "execute")]
        assert r["n"] == old[s, m]["n"]
        assert r["valid"] + r["solver_failed"] == a["valid"]
        assert r["joint_exact"] <= r["joint"] <= min(r["full_rule"], r["verified"])
        assert r["verified"] <= r["t2"] <= r["n"]
        assert r["full_rule"] <= r["full_side"] <= r["complete"] <= r["n"]
        assert r["amount"] <= r["side"] <= r["matched"]
        assert (
            r["ease_one"]
            <= r["ease_longer"]
            <= r["ease_three"]
            <= r["ease_side"]
            <= r["ease_kind"]
        )
        assert r["ease_kind"] <= min(r["ease_match"], r["ease_pred"])
        assert r["ease_match"] <= r["ease_target"]
        assert not a["ease_pred"]
        assert a["joint"] == old[s, m]["verified_rule"]
        assert a["verified"] == old[s, m]["verified"]
        assert a["full_rule"] == old[s, m]["full_rule"]
        if k != "execute":
            for f in ("t2", "verified", "iou_ppm", "f1_ppm", "t1_fail", "over"):
                assert r[f] == a[f]
        if k != "original":
            for f in (
                "matched",
                "ease_pred",
                "ease_match",
                "ease_kind",
                "ease_side",
                "side",
            ):
                assert r[f] == b[f]
        for f in ("amount", "full_rule", "ease_three", "ease_longer"):
            assert b[f] == c[f]
    for r in rows("added_ease_pairs"):
        x, y = [table[r["support"], r["method"], r[k]] for k in ("left", "right")]
        assert r["n"] == x["n"] and r["increased"] + r["decreased"] <= r["n"]
        k = r["metric"]
        if k in ("iou_ppm", "f1_ppm"):
            assert abs(x[k] - y[k] - r["sum"] / r["n"]) <= 1
        else:
            assert x[k] - y[k] == r["sum"]
        assert round(1e6 * r["sum"] / r["n"]) == r["mean_micro"]
        if k in ("joint", "verified", "t2", "full_rule"):
            assert r["increased"] - r["decreased"] == r["sum"]


def test_source_control():
    old = {
        (r["support"], r["method"]): r
        for r in rows("added_ease")
        if r["mode"] == "attach"
    }
    data = rows("ease_labels")
    ix = {(r["support"], r["method"], r["labels"]): r for r in data}
    assert len(data) == len(ix) == 16
    for (s, m, k), r in ix.items():
        if k == "program":
            for key in set(r) & set(old[s, m]):
                assert r[key] == old[s, m][key]
        assert r["ease_false"] == r["ease_pred"] - r["ease_kind"]
        assert (
            r["ease_longer"]
            <= r["ease_three"]
            <= r["ease_side"]
            <= r["ease_kind"]
            <= r["ease_match"]
        )
        assert r["ease_one"] <= r["ease_longer"]
        assert r["joint_exact"] <= r["joint"] <= r["verified"]
        assert r["joint"] <= r["full_rule"] <= r["n"]
        assert r["matched"] == old[s, m]["matched"]
    for r in rows("ease_labels_pairs"):
        a, b = [ix[r["support"], r["method"], k] for k in ("program", "geometry")]
        assert r["n"] == a["n"] == b["n"]
        assert a[r["metric"]] - b[r["metric"]] == r["delta"]
        assert r["gain"] + r["loss"] <= r["n"]
        if r["metric"] in ("joint", "joint_exact", "full_rule"):
            assert r["gain"] - r["loss"] == r["delta"]


def test_geometric_sweep():
    data = rows("ease_thresholds")
    ix = {(r["support"], r["minimum"]): r for r in data}
    assert len(ix) == len(data) == 24
    for s in ("total", "unseen"):
        assert ix[s, 10]["ease_pred"] == 0
        for j in range(11):
            x = ix[s, j]
            assert x["ease_three"] <= x["ease_side"] <= x["ease_kind"] <= x["ease_pred"]
            assert x["joint_exact"] <= x["joint"] <= x["full_rule"] <= x["n"]
    for r in rows("ease_labels"):
        if r["method"] == "separate":
            x = ix[r["support"], 0 if r["labels"] == "geometry" else "program"]
            for k in set(x) & set(r):
                assert x[k] == r[k]
    contrasts = rows("ease_threshold_pairs")
    assert len(contrasts) == 2 * 11 * 8
    for r in contrasts:
        a, b = ix[r["support"], "program"], ix[r["support"], r["minimum"]]
        assert r["delta"] == a[r["metric"]] - b[r["metric"]]
        assert r["gain"] + r["loss"] <= r["n"]
        if r["metric"] in ("joint", "joint_exact", "full_rule"):
            assert r["gain"] - r["loss"] == r["delta"]


def test_clusters_reselect_cutoff():
    grid = {r["minimum"]: r for r in rows("ease_thresholds") if r["support"] == "total"}
    data = rows("ease_clusters")
    assert len(data) == 12
    for r in data:
        k = r["metric"]
        assert r["program"] == grid["program"][k]
        assert (
            r["measured"] == grid[r["minimum"]][k] == max(grid[j][k] for j in range(11))
        )
        assert r["gap"] == r["program"] - r["measured"]
        assert r["worst_leave_one_gap"] <= r["gap"] - r["top_gain"]
        assert r["positive"] + r["negative"] <= r["groups"] <= r["n"] == 500
        assert r["low_ppm"] <= r["high_ppm"]
        if r["scope"] == "design":
            assert r["groups"] == 500 and r["largest"] == 1
            if k in ("joint", "joint_exact"):
                assert r["positive"] - r["negative"] == r["gap"]
