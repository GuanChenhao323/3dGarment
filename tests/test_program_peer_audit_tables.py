from tests.test_degree_forest_tables import records


def test_joint_bound_reproduction_and_peer_subsets():
    for a, b in zip(
        records("program_conflicts_bounds"), records("program_peer_bounds"), strict=True
    ):
        assert (a["key"], a["groups"]) == (b["key"], b["groups"])
        assert a["loss"] + b["maximum"] == b["n"] == a["designs"]
    rows = records("program_peer_support")
    assert len(rows) == 3
    for r in rows:
        assert r["none"] + r["all"] + r["choice"] == r["n"]
        assert r["hits"] == r["choice_hits"] + r["all"]
        assert r["hits"] <= r["whole"] == r["choice"] + r["all"]
        assert r["whole"] <= r["bundle"] <= r["scalar"] <= r["n"]
        assert abs(float(r["expected"]) - float(r["choice_expected"]) - r["all"]) < 1e-5
    for r, t in zip(rows[:2], records("program_conflicts_exchange"), strict=True):
        assert all(r[k] == t[k] for k in ("n", "groups", "group", "hits", "expected"))
    assert rows[1]["none"] == 1963 and rows[1]["scalar"] == 906
    assert rows[2]["choice"] == rows[1]["choice"] == 795
