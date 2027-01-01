from tests.test_degree_forest_tables import records


def test_reader_changes_at_fixed_order():
    t = {(r["group"], r["method"]): r for r in records("layout_reader_scores")}
    assert len(t) == 18
    for r in records("bundle_success_scores"):
        if r["group"] in ("all", "unseen", "novel") and r["method"] in (
            "height",
            "shared",
        ):
            assert t[r["group"], r["method"]] == r
    p = {
        (r["group"], r["arm"], r["control"], r["metric"]): r
        for r in records("layout_reader_pairs")
    }
    assert len(p) == 231
    for (g, a, b, k), r in p.items():
        x, y = t[g, a], t[g, b]
        assert x["kind"] >= x["side"] >= x["signed"] >= x["exact"]
        assert (
            x["exact_kind"] >= x["exact_side"] >= x["exact"]
            and x["side"] >= x["exact_side"]
        )
        assert x["bundles"] == y["bundles"] and x["n"] == y["n"]
        assert x[k] - y[k] == r["gain"] - r["loss"]
        assert round(1e6 * (x[k] - y[k]) / x["designs"]) == r["delta_ppm"]
    for r in records("layout_reader_paths"):
        key = tuple(r[k] for k in ("group", "arm", "control"))
        for j, k in (("gain", "new_pass"), ("loss", "lost_pass")):
            assert r["side_" + j] == p[key + ("side",)][j]
            assert r[k] + r["amount_" + j] == p[key + ("signed",)][j]
    (gate,) = records("layout_reader_gate")
    b = t["all", "both"]
    for a in ("height", "shared", "permuted"):
        assert gate[a] == b["signed"] - t["all", a]["signed"]
    for k in ("side", "exact"):
        assert gate[k] == b[k] - t["all", "height"][k]
    assert gate["novel"] == t["novel", "both"]["signed"]
    assert gate["draw"] == int(
        min(gate[k] for k in ("height", "shared", "permuted")) >= 5
        and min(gate["side"], gate["exact"]) >= 0
        and gate["novel"] > 0
    )
