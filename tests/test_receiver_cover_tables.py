from tests.test_degree_forest_tables import records


def test_receiver_cover_training_and_capacity():
    tr = {r["arm"]: r for r in records("receiver_cover_training")}
    (gate,) = records("receiver_cover_gate")
    c = {r["group"]: r for r in records("receiver_cover_scores")}
    assert len(tr) == 4 and len(c) == 5
    for r in records("receiver_budget_capacity"):
        assert all(c[r["group"]][k] == v for k, v in r.items())
    for r in c.values():
        assert r["median"] <= min(r[k] for k in ("minimum", "matched", "minimax"))
        assert max(r[k] for k in ("minimum", "matched", "minimax")) <= r["observed"]
    assert gate["select"] == int(c["all"]["minimax"] - c["all"]["median"] >= 126)
    assert gate["minimum_entries"] <= gate["budget"] < gate["tighter_entries"]
    assert gate["tolerance_um"] == tr["minimax"]["worst_um"]
    for m in ("receiver", "matched", "minimax"):
        assert tr[m]["entries"] == gate["budget"] == 13933
    assert tr["minimum"]["worst_um"] <= 3000 and not tr["minimum"]["failures"]
    assert tr["minimum"]["above15"] > 0
    for m in (
        "entries",
        "scalars",
        "occurrences",
        "max_options",
        "above15",
        "index_bits",
    ):
        assert tr["minimax"][m] == tr["matched"][m]
    for r in records("receiver_cover_pairs"):
        a = c[r["group"]]
        assert a["minimax"] - a[r["control"]] == r["gain"] - r["loss"]
    for r in records("receiver_cover_intervals"):
        assert r["groups"] == 325 and r["delta_ppm"] == 2000 * (r["gain"] - r["loss"])
