from tests.test_degree_forest_tables import records


def test_rank_budget():
    previous = {
        (r["group"], r["arm"]): r
        for r in records("occupancy_distance")
        if r["metric"] == "oriented" and r["arm"] != "joint"
    }
    rows = records("occupancy_rank")
    total = {(r["group"], r["arm"]): r for r in rows if r["add"] < 0}
    assert total.keys() == previous.keys() and len(rows) == 72
    for (g, a), r in total.items():
        b = previous[g, a]
        assert r["eligible"] == b["two"] + b["four"]
        sub = [x for x in rows if (x["group"], x["arm"]) == (g, a) and x["add"] >= 0]
        assert len(sub) == 8
        for k in (
            "eligible",
            "size",
            "shift",
            "local",
            "optimal_masks",
            "unique",
            "panels_1",
            "panels_2",
            "panels_3",
            "panels_4",
        ):
            assert r[k] == sum(x[k] for x in sub)
        assert abs(r["expected_micro"] - sum(x["expected_micro"] for x in sub)) <= 4
        for k, d in (("two", 2), ("four", 4)):
            assert sum(x["eligible"] for x in sub if x["add"] + x["drop"] == d) == b[k]
    for r in rows:
        n = r["eligible"]
        assert n == sum(r["panels_" + str(j)] for j in range(1, 5))
        assert r["optimal_masks"] >= n >= r["unique"]
        assert 0 <= r["expected_micro"] <= n * 10**6
        assert all(0 <= r[k] <= n for k in ("local", "shift", "size"))
    pairs = records("occupancy_pairs")
    assert len(pairs) == 16
    for x in pairs:
        r = total[x["group"], x["arm"]]
        assert x["gain"] + x["loss"] + x["tie"] == r["eligible"]
        assert x["gain"] - x["loss"] == r["local"] - r[x["control"]]

    def ok(r):
        return r["local"] > max(r["size"], r["shift"], r["expected_micro"] / 1e6)

    assert records("occupancy_gate") == [
        {
            k: int(
                ok(total["novel", k])
                and ok(total["all", k])
                and total["novel", k]["local"] >= 3
            )
            for k in ("geometry", "program")
        }
    ]
