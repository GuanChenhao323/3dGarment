from tests.test_degree_forest_tables import records


def test_reader_changes_at_fixed_order():
    t = {(r["group"], r["method"]): r for r in records("incident_transfer_scores")}
    assert len(t) == 24
    for r in records("layout_reader_scores"):
        if r["method"] in ("height", "both"):
            assert all(r[k] == v for k, v in t[r["group"], r["method"]].items())
    p = {
        (r["group"], r["arm"], r["control"], r["metric"]): r
        for r in records("incident_transfer_pairs")
    }
    assert len(p) == 357
    for (g, a, b, k), r in p.items():
        x, y = t[g, a], t[g, b]
        assert x["kind"] >= x["side"] >= x["signed"] >= x["exact"]
        assert (
            x["exact_kind"] >= x["exact_side"] >= x["exact"]
            and x["side"] >= x["exact_side"]
        )
        assert x["n"] == y["n"]
        assert x[k] - y[k] == r["gain"] - r["loss"]
        assert round(1e6 * (x[k] - y[k]) / x["designs"]) == r["delta_ppm"]
    for r in records("incident_transfer_paths"):
        key = tuple(r[k] for k in ("group", "arm", "control"))
        for j, k in (("gain", "new_pass"), ("loss", "lost_pass")):
            assert r["side_" + j] == p[key + ("side",)][j]
            assert r[k] + r["amount_" + j] == p[key + ("signed",)][j]
    (gate,) = records("incident_transfer_gate")
    b = t["all", "pair_mix"]
    for a in ("height", "both"):
        assert gate[a] == b["signed"] - t["all", a]["signed"]
    for k in ("side", "exact"):
        assert gate[k] == b[k] - t["all", "height"][k]
    assert gate["novel"] == t["novel", "pair_mix"]["signed"]
    assert gate["draw"] == int(
        min(gate[k] for k in ("height", "both")) >= 5
        and min(gate["side"], gate["exact"]) >= 0
        and gate["novel"] > 0
    )
