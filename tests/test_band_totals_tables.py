from tests.test_degree_forest_tables import records


def test_forecast_and_layout_conservation():
    t = {(x["group"], x["method"]): x for x in records("band_totals_scores")}
    assert len(t) == 16
    for g, n in zip(
        ("all", "unseen", "novel", "missing"), (500, 111, 42, 26), strict=True
    ):
        for m in ("height", "split", "permuted", "intact"):
            v = t[g, m]
            assert v["n"] == v["valid"] == n
            assert v["top4_stitches"] >= v["top4"] >= v["proposal"]
            assert abs(v["proposal"] - v["both"]) <= v["infeasible"] + v["limit"]
            assert v["exact"] <= v["oriented"] <= v["incidence"] <= v["both"]
            assert v["changed"] + v["limit"] + v["infeasible"] <= n
            if m == "height":
                assert v["changed"] == 0
    assert t["novel", "height"]["incidence"] == 8
    assert t["all", "height"]["oriented"] == 323
    for r in records("band_totals_pairs"):
        m, k, g = r["metric"], r["control"], r["group"]
        assert r["gain"] - r["loss"] == t[g, "split"][m] - t[g, k][m]
    for x in records("band_totals_intervals"):
        assert x["groups"] == 325 and x["delta_ppm"] == 2000 * (x["gain"] - x["loss"])
    s = t["novel", "split"]["incidence"]
    draw = int(
        s >= 10
        and s > max(t["novel", m]["incidence"] for m in ("intact", "permuted"))
        and t["all", "split"]["oriented"] >= 318
    )
    assert records("band_totals_gate") == [
        {"draw": draw, "expand": int(not draw and t["missing", "split"]["top4"] >= 4)}
    ]
