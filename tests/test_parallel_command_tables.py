from tests.test_degree_forest_tables import records


def test_same_images_and_recovered_commands():
    s = {r["method"]: r for r in records("parallel_scores")}
    assert len(s) == 5
    for x in s.values():
        assert x["n"] == 500
        assert 0 <= x["joint"] <= x["verified"] <= x["strict"] <= x["t2"]
        assert x["joint"] <= x["full_rule"]
    for x in records("parallel_options")[:3]:
        r = s[x["method"]]
        assert x["full"] == r["full_rule"] and x["correct"] == r["correct"]
    for arm, name in (
        ("independent", "program_emitted"),
        ("lookup", "geometry_procedure"),
    ):
        old = next(x for x in records("paired8_lookup_scores") if x["method"] == name)
        assert all(old[k] == v for k, v in s[arm].items() if k != "method")
    c = next(
        x for x in records("transfer_protect_scores") if x["method"] == "full_continued"
    )
    assert all(
        s["continued"][k] == c[k]
        for k in ("t2", "verified", "joint", "iou_ppm", "f1_ppm")
    )
    pairs = records("parallel_pairs")
    assert len({(x["control"], x["metric"]) for x in pairs}) == len(pairs) == 20
    for x in pairs:
        m = x["metric"]
        diff = x["gain"] - x["loss"]
        assert diff == s["transfer"][m] - s[x["control"]][m]
        assert x["delta_ppm"] == diff * 2000 and x["groups"] == 325
        assert x["lo_ppm"] <= x["delta_ppm"] <= x["hi_ppm"]


def test_transfer_accounting():
    rows = records("parallel_coverage")
    assert len(rows) == 16
    assert all(
        x["shared_diff"] + x["fallback_diff"]
        == x["different"]
        == x["kind_diff"] + x["direction_diff"] + x["value_diff"]
        for x in rows
    )
    assert all(x["fallback_diff"] == 0 for x in rows if x["coverage"] == "full")
    assert [
        sum(r[k] for r in rows)
        for k in (
            "n",
            "count",
            "overlap",
            "transfer",
            "placebo",
            "changed",
            "rule",
            "lookup",
        )
    ] == [500, 12452, 8046, 1761, 4, 273, 71, 63]
    assert sum(x["n"] for x in rows if x["coverage"] == "rejected") == 26
    for r in records("parallel_pairs"):
        if r["control"] == "continued" and r["metric"] == "joint":
            for k in ("gain", "loss"):
                assert r[k] == sum(x["n"] for x in rows if x["joint"] == k)
