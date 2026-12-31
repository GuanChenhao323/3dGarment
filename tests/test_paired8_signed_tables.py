from tests.test_degree_forest_tables import records


def test_signed_checks_against_8b():
    direction = {r["method"]: r for r in records("paired8_direction")}
    totals = records("paired8_signed_residual")
    assert len(totals) == 30
    for k in {r["arm"] for r in totals}:
        rows = {r["subset"]: r for r in totals if r["arm"] == k}
        a = rows["signed"]
        assert (
            a["verified"] == direction[k]["verified"]
            and a["joint"] == direction[k]["joint"]
        )
        assert a["complete"] == direction[k]["complete"]
        assert a["n"] == (189 if k.startswith("geometry") else 182)
        for r in rows.values():
            assert r["n"] == r["signed"]
            assert r["edges"] == r["complete"] <= r["panels"] <= r["n"]
            assert r["verified"] <= r["residual"] <= r["n"]
            assert (
                r["joint"]
                <= r["optimistic"]
                <= r["together"]
                <= min(r["commands"], r["residual"])
            )
            assert r["panel_together"] <= min(r["panel_residual"], r["together"])
            assert r["panel_residual"] <= min(r["panels"], r["residual"])
        for m in a:
            if m in ("arm", "subset"):
                continue
            assert a[m] == rows["complete"][m] + rows["missing"][m]
            assert rows["missing"][m] == rows["discordant"][m] + rows["other"][m]
    (z,) = records("paired8_signed_decision")
    x = [
        r
        for r in totals
        if r["subset"] == "discordant"
        and r["arm"] in ("program_emitted", "geometry_procedure")
    ]
    assert sum(r["n"] for r in x) == z["n"] == 12
    assert sum(r["residual"] for r in x) == z["residual"]
    assert z["next"] == ("assignment" if z["residual"] >= 6 else "motion")
