from tests.test_degree_forest_tables import records


def test_rank_mask_support_and_scores():
    scores = {(r["group"], r["arm"]): r for r in records("rank_mask_scores")}
    assert len(scores) == 12
    limits = {r["group"]: r for r in records("rank_mask_limits")}
    assert set(limits) == {"all", "unseen", "novel", "short"}
    for g, n in (("all", 500), ("unseen", 111), ("novel", 42), ("short", 6)):
        b = limits[g]
        assert b["n"] == b["valid"] == n
        assert (
            b["exact"] + b["one"]
            <= b["legal"]
            <= b["mask"]
            <= b["oriented"]
            <= b["incidence"]
        )
        if g == "short":
            assert (b["incidence"], b["oriented"], b["exact"]) == (4, 3, 0)
            continue
        for a in ("height", "mask", "balanced", "peak"):
            r = scores[g, a]
            assert r["valid"] == r["n"] == n
            assert r["oriented"] == b["oriented"] and r["incidence"] == b["incidence"]
            assert r["exact"] <= r["collapsed"] <= r["oriented"]
            assert r["exact"] <= b["legal"]
            assert r["commands"] <= r["changed"] <= n
            assert r["named"] <= r["complete"]
    for p in records("rank_mask_pairs"):
        g, k, h, m = (p[x] for x in ("group", "arm", "control", "metric"))
        assert scores[g, k][m] - scores[g, h][m] == p["gain"] - p["loss"]
    intervals = records("rank_mask_intervals")
    assert len(intervals) == 20
    for p in intervals:
        assert p["groups"] == 325 and p["delta_ppm"] == 2000 * (p["gain"] - p["loss"])
    advance = int(
        scores["all", "balanced"]["exact"] >= scores["all", "height"]["exact"] + 5
        and scores["all", "balanced"]["named"] >= scores["all", "height"]["named"]
        and scores["novel", "balanced"]["exact"] >= scores["novel", "height"]["exact"]
    )
    assert records("rank_mask_gate") == [{"draw": advance}]
