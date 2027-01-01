from tests.test_degree_forest_tables import records


def test_crossed_maps_preserve_both_parents():
    rows = records("edit_map_scores")
    scores = {(r["endpoint"], r["group"], r["map"]): r for r in rows}
    assert len(scores) == len(rows) == 16
    for r in records("edited_join_maps"):
        key = r["endpoint"], r["group"]
        gg = scores[(*key, "gg")]
        nn = scores[(*key, "nn")]
        assert gg["oriented"] == r["oriented"]
        assert gg["full"] == r["geometry"] + r["both"]
        assert (nn["gain"], nn["loss"]) == (r["named"], r["geometry"])
        for arm in ("gg", "gn", "ng", "nn"):
            s = scores[(*key, arm)]
            assert s["edits"] == r["edits"]
            assert s["targets"] == gg["targets"]
            assert 0 <= s["oriented"] <= s["full"] <= s["edits"]
            assert 0 <= s["flip_hits"] <= s["hits"] <= s["targets"]
            assert s["full"] - gg["full"] == s["gain"] - s["loss"]


def test_partition_preserves_counts_and_costs():
    rows = records("edit_map_costs")
    costs = {(r["endpoint"], r["group"], r["event"]): r for r in rows}
    assert len(costs) == len(rows) == 28
    for s in records("edit_map_scores"):
        if s["map"] != "nn":
            continue
        key = s["endpoint"], s["group"]
        named = costs[(*key, "named_only")]
        assert named["n"] == s["gain"]
        assert costs[(*key, "geometry_only")]["n"] == s["loss"]
        assert costs[(*key, "all")]["n"] == s["edits"]
        for metric, total in named.items():
            if isinstance(total, int):
                assert total == sum(
                    costs[(*key, part)][metric]
                    for part in (
                        "panel_only_fix",
                        "edge_only_fix",
                        "either_fix",
                        "both_required",
                    )
                )
    for r in rows:
        assert 0 <= r["over_three"] <= r["cost_pairs"] <= r["n"]
        missing = r["n"] - r["cost_pairs"]
        assert (
            max(r["no_geometry"], r["no_named"])
            <= missing
            <= r["no_geometry"] + r["no_named"]
        )
