from tests.test_degree_forest_tables import records


def test_nested_observation_capacity():
    s = {
        r["group"]: r
        for r in records("rank_command_scores")
        if r["arm"] == "legal_menu"
    }
    (d,) = records("rank_command_decision")
    s["new"] = {**d, "n": d["new"]}
    rows = records("rank_observed_scores")
    assert len(rows) == 5
    for r in rows:
        t = s[r["group"]]
        assert t["n"] == r["n"]
        assert t["full"] == r["median"] <= r["compact"] <= r["observed"] <= t["donor"]
        assert r["discarded"] == r["observed"] - r["compact"]
        assert r["restored"] == r["observed"] - r["median"]
        assert r["outside"] + r["restored"] == r["eligible"] == t["donor"] - r["median"]
    (a,) = [r for r in rows if r["group"] == "all"]
    assert records("rank_observed_gate") == [
        {
            "compact": int(
                2 * a["restored"] >= a["eligible"]
                and 10 * a["discarded"] <= a["restored"]
            )
        }
    ]
