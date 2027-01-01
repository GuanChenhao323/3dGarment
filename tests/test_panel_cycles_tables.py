from tests.test_degree_forest_tables import records


def test_signed_controls_and_historical_reproduction():
    rows = records("panel_cycles_scores")
    tab = {(r["version"], r["group"], r["arm"]): r for r in rows}
    assert len(rows) == len(tab) == 30
    history = {
        r["group"]: r for r in records("count_prefix_scores") if r["arm"] == "height"
    }
    for (v, g, k), r in tab.items():
        assert (
            r["n"]
            == history[g]["n"]
            == r["valid"] + r["limit"] + r["infeasible"] + r["dependency"]
        )
        assert (
            r["full"]
            <= r["directed"]
            <= r["kind"]
            <= r["oriented"]
            <= r["sewn_order"]
            <= r["incidence"]
            <= r["both"]
            <= min(r["stitches"], r["panels"])
            <= r["valid"]
        )
        assert (
            r["exact"] <= r["oriented"]
            and r["lookup_full"] <= r["lookup_directed"] <= r["oriented"]
        )
        assert r["shape_bad"] <= r["role_bad"] <= r["bad_panels"]
        assert r["edited_ops"] <= r["same_plan"] <= r["same_counts"]
        assert r["same_counts"] + r["different_counts"] <= r["valid"]
        assert r["typed_support"] <= r["shape_support"] <= r["n"]
        for m in ("typed_support", "shape_support"):
            assert r[m] == tab[v, g, "height"][m]
            assert tab["physical", g, k][m] >= tab["ordered", g, k][m]
        if k == "height":
            for m in (
                "valid",
                "panels",
                "stitches",
                "both",
                "incidence",
                "sewn_order",
                "oriented",
                "exact",
                "kind",
                "directed",
                "full",
                "lookup_full",
                "lookup_directed",
            ):
                assert r[m] == history[g][m]
        else:
            assert not r["shape_bad"]
            if k != "shape":
                assert not r["role_bad"]
        if k == "late":
            assert r["valid"] == r["same_plan"]
        if k == "counts":
            assert r["valid"] == r["same_counts"]


def test_cycle_decisions():
    tab = {
        (r["version"], r["group"], r["arm"]): r for r in records("panel_cycles_scores")
    }
    pairs = records("panel_cycles_pairs")
    assert len(pairs) == 270
    for r in pairs:
        a, b = (tab[r["version"], r["group"], r[k]] for k in ("arm", "control"))
        m = r["metric"]
        d = a[m] - b[m]
        assert d == r["gain"] - r["loss"]
        assert r["delta_ppm"] == round(1e6 * d / a["n"])
        if (
            r["arm"] == "late"
            and r["control"] == "shape"
            and m in ("exact", "incidence", "oriented")
        ):
            assert r["gain"] == 0
    gate = records("panel_cycles_gate")
    assert len(gate) == 6
    for r in gate:
        for g, m, col in [
            ("all", "full", "full"),
            ("unseen", "full", "unseen_full"),
            ("unseen", "oriented", "unseen_signed"),
        ]:
            a, b, c = (
                tab[r["version"], g, k][m] for k in (r["arm"], "shape", "height")
            )
            assert r[col] == min(a - b, a - c)
        assert r["advance"] == int(
            r["full"] >= 5 and min(r["unseen_full"], r["unseen_signed"]) >= 0
        )
