from tests.test_plan_evidence_tables import read


def test_unchanged_roles_and_subset_accounting():
    source = {(r["group"], r["arm"], r["reader"]): r for r in read("mixture_scores")}
    grid = {
        (r["group"], r["arm"]): r
        for r in read("mixture_support")
        if r["reader"] == "shared"
    }
    t = {(r["group"], r["arm"], r["reader"]): r for r in read("ratio_signed_scores")}
    pairs = read("ratio_signed_pairs")
    assert len(t) == 72 and len(pairs) == 60
    for (g, a, k), r in t.items():
        z = grid[g, a]
        assert r["n"] == z["n"] and r["kept"] + r["lost"] == z["pass"]
        assert r["new_grid"] <= z["unsupported"] and r["selected"] <= z["selection"]
        assert r["full"] == r["new_grid"] + r["kept"] + r["selected"]
        if k in ("shared", "snapped"):
            assert not r["new_grid"]
        if k == "shared":
            assert (r["full"], r["edits"]) == (
                source[g, a, k]["full"],
                source[g, a, k]["edits_full"],
            )
    for z in pairs:
        g, a = z["group"], z["arm"]
        b = t[g, a, z["control"]]
        delta = t[g, a, "physical"]["full"] - b["full"]
        assert z["higher"] - z["lower"] == delta
        assert z["delta"] == round(1e6 * delta / b["n"])
    h = {k: r["full"] for (g, a, k), r in t.items() if (g, a) == ("all", "height")}
    flags = {"early": int(h["physical"] >= 5 + max(h["classic"], h["shared"]))}
    for (g, a, k), r in t.items():
        if (g, k) == ("novel", "physical"):
            gain = r["selected"] + r["new_grid"]
            flags[a] = int(gain > 0 and gain >= r["lost"])
    assert read("ratio_signed_gate") == [flags]
