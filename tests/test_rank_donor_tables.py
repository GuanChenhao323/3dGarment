from tests.test_degree_forest_tables import records


def test_recovery():
    rows = records("rank_donors")
    t = {(r["group"], r["policy"]): r for r in rows}
    assert len(rows) == len(t) == 24
    hist = records("rank_donor_histogram")
    src = {r["group"]: r for r in records("rank_position") if r["policy"] == "source"}
    for r in records("rank_position_support"):
        g = r["group"]
        for m in ("complete", "flip", "roles", "named", "mode_named"):
            a = t[g, "source"][m]
            assert src[g][m] == a
            if m != "flip":
                assert (
                    t[g, "any"][m] == r["near" + ("_" + m if m != "complete" else "")]
                )
            for k in ("all1", "all4", "all8", "all16"):
                assert a <= t[g, k][m] <= t[g, "one"][m]
            for j, k in enumerate(("source", "one", "two", "any")):
                assert t[g, k][m] == sum(
                    v["count"]
                    for v in hist
                    if v["group"] == g
                    and v["metric"] == m
                    and (j == 3 or v["images"] <= j)
                )
    for r in rows:
        assert r["n"] >= r["complete"] >= r["roles"] >= r["named"] >= 0
        assert r["complete"] >= r["flip"] >= 0 and r["complete"] >= r["mode_named"] >= 0
    assert records("rank_donor_gate") == [
        {
            k: int(t["all", k]["named"] >= 92 and t["unseen", k]["named"] >= 5)
            for k in ("all16", "one")
        }
    ]
