from tests.test_degree_forest_tables import records


def test_assignment_against_signed_bounds():
    prev = {(r["arm"], r["subset"]): r for r in records("paired8_signed_residual")}
    rows = records("paired8_free_scores")
    changes = records("paired8_free_changes")
    assert len(rows) == 72 and len(changes) == 288
    by = {(r["arm"], r["subset"], r["method"]): r for r in rows}
    assert len(by) == 72
    for (k, g, m), r in by.items():
        assert r["stable"] <= min(r["match"], r["post"]) <= r["signed"] <= r["n"]
        assert r["joint_proxy"] <= r["clean"] <= min(r["stable"], r["residual"])
        assert r["joint_proxy"] <= r["command"] <= r["match"]
        assert r["residual"] <= r["match"]
        if g == "compatible":
            assert r["n"] == prev[k, "discordant"]["residual"]
            continue
        z = prev[k, "signed" if g == "all" else g]
        assert r["n"] == (500 if g == "all" else z["n"])
        assert r["signed"] == z["n"]
        assert (
            r["clean"] <= z["panel_residual"]
            and r["joint_proxy"] <= z["panel_together"]
        )
        if m == "original":
            assert r["match"] == z["complete"] and not r["different"]
            assert r["clean"] >= z["verified"] and r["joint_proxy"] >= z["joint"]
        if m == "constrained":
            assert r["match"] == z["panels"]
    for x in changes:
        k, g, m, a = (x[t] for t in ("arm", "subset", "method", "metric"))
        assert by[k, g, m][a] - by[k, g, "original"][a] == x["gain"] - x["loss"]
    (gate,) = records("paired8_free_gate")
    wins = sum(
        r["clean"] for (k, g, m), r in by.items() if (g, m) == ("compatible", "sewn")
    )
    losses = sum(
        x["loss"]
        for x in changes
        if (x["subset"], x["method"], x["metric"]) == ("all", "sewn", "clean")
    )
    assert gate == {
        "wins": wins,
        "losses": losses,
        "passes": int(wins >= 4 and not losses),
    }
