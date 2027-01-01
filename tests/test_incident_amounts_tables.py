from tests.test_degree_forest_tables import records


def test_crossed_numbers_change_only_numerics():
    t = {(r["group"], r["method"]): r for r in records("incident_amounts_scores")}
    assert len(t) == 36
    sources = {
        "incident_transfer_scores": {
            "height": "height_median",
            "both": "both_layout",
            "pair_mix": "pair_median",
            "incident_mix": "incident_median",
        },
        "bundle_success_scores": {"locked": "height_image"},
    }
    for name, lookup in sources.items():
        for z in records(name):
            if z["method"] in lookup and z["group"] in ("all", "unseen", "novel"):
                r = t[z["group"], lookup[z["method"]]]
                assert all(z[k] == r[k] for k in r if k != "method")
    for (g, a), r in t.items():
        ref = t[g, a.split("_")[0] + "_median"]
        assert all(
            ref[k] == r[k]
            for k in (
                "role_edits",
                "kind",
                "side",
                "exact_kind",
                "exact_side",
                "n",
                "designs",
            )
        )
        assert r["exact"] <= r["signed"] <= r["side"]
    p = {
        (r["group"], r["arm"], r["control"], r["metric"]): r
        for r in records("incident_amounts_pairs")
    }
    assert len(p) == 273
    for (g, a, b, k), v in p.items():
        assert t[g, a][k] - t[g, b][k] == v["gain"] - v["loss"]
    for r in records("incident_amounts_paths"):
        key = tuple(r[k] for k in ("group", "arm", "control"))
        for j, k in (("gain", "new_pass"), ("loss", "lost_pass")):
            assert r["side_" + j] == p[key + ("side",)][j]
            assert r[k] + r["amount_" + j] == p[key + ("signed",)][j]
    (gate,) = records("incident_amounts_gate")
    for k in ("side", "signed", "exact"):
        assert gate[k] == t["all", "pair_layout"][k] - t["all", "height_median"][k]
    assert (
        gate["both"]
        == t["all", "pair_layout"]["signed"] - t["all", "both_layout"]["signed"]
    )
    assert gate["novel"] == t["novel", "pair_layout"]["signed"]
    assert gate["draw"] == int(
        gate["signed"] >= 5
        and gate["both"] >= 1
        and min(gate["side"], gate["exact"]) >= 0
        and gate["novel"] >= 1
    )
