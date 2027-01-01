from tests.test_degree_forest_tables import records


def test_complete_bundles():
    rows = records("bundle_success_scores")
    t = {(r["group"], r["method"]): r for r in rows}
    assert len(t) == len(rows) == 20
    support = {
        (r["group"], r["reader"], r["resolution"]): r
        for r in records("transition_amount_scores")
        if r["pool"] == "height"
    }
    for (g, k), r in t.items():
        arm = "operations" if k in ("height", "locked") else "menu"
        level = {"height": "median", "local": "local"}.get(k, "shared")
        assert r["designs"] >= r["kind"] >= r["side"] >= r["signed"] >= r["exact"]
        assert r["kind"] >= r["exact_kind"] >= r["exact_side"] >= r["exact"]
        assert r["side"] >= r["exact_side"]
        assert r["labels"] <= r["bundles"]
        assert r["designs"] >= r["changed"] >= r["new_role"]
        assert r["edits"] >= r["role_edits"] >= r["new_role"]
        for m, z in (("signed", "sewn"), ("exact", "exact")):
            assert r[m] <= support[g, arm, z][level]
            if k == "height":
                assert r[m] == support[g, arm, z][level]
        if k == "locked":
            assert (
                r["new_role"] == r["labels"] == 0
                and r["side"] == t[g, "height"]["side"]
            )
    pairs = records("bundle_success_pairs")
    assert len(pairs) == 196
    paths = {
        (r["group"], r["method"], r["control"]): r
        for r in records("bundle_success_paths")
    }
    assert len(paths) == 28
    for r in pairs:
        g, k, c, m = (r[j] for j in ("group", "method", "control", "metric"))
        z = paths[g, k, c]
        assert r["gain"] - r["loss"] == t[g, k][m] - t[g, c][m]
        if g == "all":
            assert r["groups"] == 325 and r["delta_ppm"] == 2000 * (
                r["gain"] - r["loss"]
            )
        if m == "signed":
            assert r["gain"] == z["new_pass"] + z["amount_gain"]
            assert r["loss"] == z["lost_pass"] + z["amount_loss"]
        if m == "side":
            assert r["gain"] == z["side_gain"] and r["loss"] == z["side_loss"]
            assert z["retained"] == t[g, k]["side"] - r["gain"]
    (gate,) = records("bundle_success_gate")
    a, b = t["all", "shared"], t["all", "height"]
    assert gate["signed"] == int(a["signed"] >= b["signed"] + 5)
    assert gate["controls"] == int(
        all(a["signed"] > t["all", k]["signed"] for k in ("local", "locked", "shift"))
    )
    for k in ("exact", "named"):
        assert gate[k] == int(a[k] >= b[k])
    assert gate["advance"] == int(
        all(gate[k] for k in ("signed", "controls", "exact", "named"))
    )
    assert gate["novel"] == int(
        t["novel", "shared"]["signed"] >= t["novel", "height"]["signed"] + 2
    )
