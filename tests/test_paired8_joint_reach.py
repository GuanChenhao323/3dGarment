from tests.test_degree_forest_tables import records


def test_joint_reach_stages():
    bounds = records("signed_reach")
    signed = {(r["arm"], r["subset"]): r for r in records("paired8_signed_residual")}
    result = records("paired8_joint_reach")
    assert len(result) == 4
    for r in result:
        k, g = r["arm"], r["group"]
        z = signed[k, g]
        n = sum(
            t["both10"]
            for t in bounds
            if t["arm"] == k.split("_")[0]
            and (t["group"] == "complete") == (g == "complete")
        )
        assert z["n"] == r["n"]
        assert z["n"] - z["commands"] == r["wrong"]
        assert z["commands"] - n == r["excluded"]
        assert n - z["together"] == r["unresolved"]
        assert z["together"] == r["solved"]
        if g == "missing":
            assert not r["unresolved"]
