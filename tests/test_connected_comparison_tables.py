from tests.test_completed_tables import rows


def indexed(name, n):
    data = rows("connected_" + name)
    result = {(r["support"], r["method"]): r for r in data}
    assert len(result) == len(data) == n
    return result


def test_merged_lists_include_originals():
    t = indexed("proposals", 20)
    for (group, m), r in t.items():
        assert r["n"] == {"all": 500, "unseen": 111, "runs": 63, "output": 54}[group]
        assert 0 <= r["new"] <= r["paths"]
        for metric in ("exact", "runs", "count", "valid"):
            assert (
                r["best_" + metric]
                <= r["eight_" + metric]
                <= r["pool_" + metric]
                <= r["n"]
            )
            if m.startswith("plain_"):
                left = t[group, "plain"]
                right = t[group, m.removeprefix("plain_")]
                assert left["paths"] + right["paths"] == r["paths"]
                k = "pool_" + metric
                assert max(left[k], right[k]) <= r[k] <= left[k] + right[k]
    (a,) = rows("connected_access")
    assert t["unseen", "connected"]["pool_exact"] == a["capped"]
    for r in rows("connected_moves"):
        field = r["mode"] + "_" + r["metric"]
        assert (
            r["gain"] - r["loss"]
            == r["delta"]
            == t[r["support"], r["method"]][field] - t[r["support"], r["base"]][field]
        )


def test_graded_lists_preserve_baseline():
    t = indexed("closure", 24)
    proposals = indexed("proposals", 20)
    previous = {(r["support"], r["method"]): r for r in rows("geometry_controls_500")}
    for (group, m), r in t.items():
        if m == "native_plain" and group in ("all", "unseen"):
            prev = previous["total" if group == "all" else group, "separate"]
            assert all(
                v == prev[k]
                for k, v in r.items()
                if k not in ("exact", "method", "support")
            )
        policy, pool = m.split("_")
        p = proposals[group, "plain_" + pool if pool != "plain" else "plain"]
        if policy == "native":
            assert p["best_exact"] == r["exact"]
        assert p["pool_exact"] >= r["exact"] >= r["exact_verified"]
        assert r["verified"] <= r["strict"] <= min(r["t2"], r["complete"])
        assert r["n"] == sum(
            r[k]
            for k in (
                "valid",
                "generation_rejected",
                "relation_rejected",
                "solver_failed",
            )
        )
    for r in rows("connected_contrasts"):
        k = r["metric"]
        assert (
            r["gain"] - r["loss"]
            == r["delta"]
            == t[r["support"], r["method"]][k] - t[r["support"], r["base"]][k]
        )
