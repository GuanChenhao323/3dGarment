from tests.test_degree_forest_tables import records


def test_packed_totals_and_decision():
    rows = records("packed_image_scores")
    tab = {(r["group"], r["arm"]): r for r in rows}
    assert len(rows) == len(tab) == 12
    for (group, arm), r in tab.items():
        n = {"all": 500, "unseen": 111, "novel": 42}[group]
        assert r["n"] == n == r["valid"] == r["parsed"]
        assert (
            r["full"]
            <= r["directed"]
            <= r["kind"]
            <= r["oriented"]
            <= r["sewn_order"]
            <= r["incidence"]
            <= r["both"]
            <= min(r["stitches"], r["panels"])
        )
        assert r["exact"] <= min(r["count"], r["oriented"])
        assert r["ordered"] <= min(r["count"], r["panels"])
        assert 0 <= r["signed_pair_ppm"] <= r["pair_ppm"] <= r["ports_ppm"] <= 1000000
        if arm.endswith("_count"):
            assert r["count"] == n
    for r in records("packed_image_gate"):
        k = r["arm"]
        assert r["signed"] == tab["all", k]["oriented"]
        assert r["count_gain"] == tab["all", k + "_count"]["oriented"] - r["signed"]
        assert r["advance"] == r["count_first"] == 0
    assert [
        (tab["all", k]["oriented"], tab["all", k]["full"]) for k in ("plain", "program")
    ] == [(51, 15), (35, 28)]
    pairs = records("packed_image_pairs")
    assert len(pairs) == 84
    for p in pairs:
        a, b = [tab[p["group"], p[k]] for k in ("arm", "control")]
        assert p["gain"] - p["loss"] == a[p["metric"]] - b[p["metric"]]
        assert p["gain"] + p["loss"] <= a["n"]
        assert p["lo_ppm"] <= p["delta_ppm"] <= p["hi_ppm"]
