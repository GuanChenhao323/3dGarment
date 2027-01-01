from tests.test_degree_forest_tables import records


def test_cycle_retrieval_reproduces_amount_baseline_and_selection():
    base = {(r["group"], r["arm"]): r for r in records("cycle_amount_support")}
    rows = records("cycle_retrieval_scores")
    table = {(r["group"], r["arm"], r["mode"]): r for r in rows}
    assert len(table) == len(rows) == 50
    for (g, k, m), r in table.items():
        b = base[g, k]
        assert r["n"] == b["n"] and 0 <= r["full"] <= b["local"] <= r["n"]
        if m == "median":
            assert r["full"] == b["full"] and r["changed"] == 0
        if m in ("nearest", "vote"):
            assert r["full"] <= table[g, k, "list"]["full"]
    pairs = records("cycle_retrieval_pairs")
    assert len(pairs) == 18
    for r in pairs:
        a, b = (table[r["group"], r["arm"], m] for m in ("vote", r["control"]))
        d = a["full"] - b["full"]
        assert d == r["gain"] - r["loss"]
        assert r["delta_ppm"] == round(1e6 * d / a["n"])
    (gate,) = records("cycle_retrieval_gate")
    v = table["all", "counts", "vote"]["full"]
    assert gate["gain"] == v - base["all", "counts"]["full"]
    assert gate["vs_height"] == v - base["all", "height"]["full"]
    assert gate["vs_shift"] == v - table["all", "counts", "shift"]["full"]
    assert gate["unseen"] == table["unseen", "counts", "vote"]["full"] - max(
        base["unseen", k]["full"] for k in ("height", "counts")
    )
    assert gate["advance"] == int(
        min(gate["gain"], gate["vs_height"]) >= 5
        and gate["vs_shift"] > 0
        and gate["unseen"] >= 0
    )
