from tests.test_degree_forest_tables import records


def test_whole_program_upper_bound_and_exchange():
    a, b = records("program_conflicts_bounds")
    assert (a["key"], b["key"]) == ("rank", "named")
    assert a["loss"] == 1821 and b["loss"] == 1687
    for r in (a, b):
        assert r["groups"] - r["repeated"] + r["repeated_n"] == r["designs"] == 10000
        assert r["loss"] <= r["conflict_n"] - r["conflicts"]
        assert 0 < r["extra_groups"] <= r["loss"] - r["single_loss"]
        assert r["single_loss"] >= r["conflicts"]
    for r in records("program_conflicts_exchange"):
        assert r["n"] == b[r["group"] + "_n"]
        assert float(r["null_lo"]) < r["hits"] < float(r["null_hi"])
        assert r["delta_ppm"] == round(
            (r["hits"] - float(r["expected"])) * 1e6 / r["n"]
        )
        assert 0.05 < float(r["p"]) <= 1
