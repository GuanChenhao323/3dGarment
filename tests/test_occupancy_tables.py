from tests.test_degree_forest_tables import records


def test_partition():
    scores = records("occupancy_distance")
    paired = records("occupancy_contrast")
    previous = {
        (r["support"], r["method"]): r
        for r in records("cross_generator_scores")
        if r["subset"] == "total"
    }
    old = {
        r["group"]: r for r in records("degree_forest_scores") if r["arm"] == "joint"
    }
    lookup = {r["method"]: r for r in records("paired8_lookup_scores")}
    primary = next(
        r
        for r in records("paired8_generation_scores")
        if r["support"] == "all" and r["method"] == "geometry_raw"
    )
    assert len(scores) == 24 and len(paired) == 96
    index = {
        (r["group"], r["arm"], r["metric"], r["contrast"]): r for r in scores + paired
    }
    assert len(index) == 120
    bins = [
        "reject",
        "panels",
        "capacity",
        "sizes",
        "correct",
        "rewire",
        "two",
        "four",
        "more",
    ]
    for (g, a, m, c), r in index.items():
        assert sum(r[k] for k in bins) == r["n"]
        z = index[g, a, "oriented", c]
        assert z["sizes"] == 0
        for k in [
            "reject",
            "panels",
            "capacity",
            "t2",
            "complete",
            "procedure",
            "graph",
            "n",
        ]:
            assert z[k] == r[k]
        assert z["correct"] <= z["graph"] <= z["correct"] + z["rewire"]
        for j in [6, 7, 8, 9]:
            assert sum(z[k] for k in bins[4:j]) >= sum(r[k] for k in bins[4:j])
        if c == "all":
            for k in (
                bins
                + ["n", "graph"]
                + ([] if a == "joint" else ["t2", "complete", "procedure"])
            ):
                assert (
                    sum(
                        index[g, a, m, d][k]
                        for d in ["neither", "lost", "gained", "both"]
                    )
                    == r[k]
                )
            assert old[g]["n"] == r["n"]
            if a == "joint" or (g, a) in previous:
                ref = old[g] if a == "joint" else previous[g, a]
                assert (ref["incidence"], ref[m]) == (r["graph"], r["correct"])
            if g == "all" and a != "joint":
                raw = primary if a == "geometry" else lookup["program_emitted"]
                assert r["reject"] == raw["generation_rejected"]
                assert r["complete"] == raw["complete"]
                assert r["t2"] == raw["t2"]
                assert r["procedure"] == lookup[a + "_procedure"]["t2"]
        elif a != "joint":
            assert r["t2"] == r["n"] * int(
                c == "both" or c == ("gained" if a == "program" else "lost")
            )
