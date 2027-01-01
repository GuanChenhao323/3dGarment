from tests.test_contact_shortlist_tables import compare_tables, records


def test_reconcile_address_anchors_and_interaction():
    t, p = compare_tables(
        "address_factors",
        "contact_shortlist",
        {"global": "global", "address": "address"},
    )
    assert len(p) == 36
    interactions = records("address_factors_interactions")
    assert len(interactions) == 6
    for r in interactions:
        a = r["arm"]
        k = "k" + str(r["budget"])
        both, names, pos, glob = (
            t[a, "all", s][k] for s in ("address", "names", "position", "global")
        )
        assert (both - names - pos + glob) * 2000 == r["delta_ppm"]
    controls = {
        r["source"]: r
        for r in p
        if r["arm"] == "pair" and r["control"] == "global" and r["budget"] == 8
    }
    assert controls["names"]["lo_ppm"] > 0 > controls["position"]["lo_ppm"]
    assert [
        t["pair", "all", s]["k8"] for s in ("global", "names", "position", "address")
    ] == [136, 146, 141, 144]
    assert all(r["k32"] == 0 for (a, g, k), r in t.items() if g == "novel")
