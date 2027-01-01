from tests.test_degree_forest_tables import records


def test_old_height_and_crossed_decisions():
    scores = records("seam_edits_scores")
    assert len(scores) == 16
    t = {(r["group"], r["method"]): r for r in scores}
    prior = {
        r["group"]: r for r in records("band_totals_scores") if r["method"] == "height"
    }
    for g, z in prior.items():
        h = t[g, "height"]
        for k in (
            "n",
            "panels",
            "stitches",
            "both",
            "incidence",
            "oriented",
            "exact",
            "complete",
            "named",
            "hits",
            "valid",
        ):
            assert h[k] == z[k]
        for k in (
            "boundary_edits",
            "pair_loss",
            "signed_edits",
            "address_edits",
            "incidence",
            "oriented",
            "exact",
            "panels",
            "pred",
        ):
            assert t[g, "edge"][k] == t[g, "late"][k]
    for r in scores:
        assert r["n"] == prior[r["group"]]["n"]
        assert r["n"] == r["failed"] + r["valid"]
        assert r["named"] <= r["complete"] <= r["valid"]
        assert r["exact"] <= r["oriented"] <= r["incidence"] <= r["both"]
        assert r["hits"] <= r["side"] <= r["match"] <= min(r["pred"], r["target"])
        assert r["role_edits"] == r["pred"] + r["target"] - 2 * r["side"]
        assert r["address_edits"] == r["pred"] + r["target"] - 2 * r["match"]
        assert r["address_edits"] <= r["signed_edits"] <= r["typed_edits"]
        assert r["role_edits"] <= r["typed_edits"]
        assert r["pair_loss"] == r["signed_edits"] + r["boundary_edits"]
        assert r["item_loss"] == r["typed_edits"] + r["boundary_edits"]
    pairs = records("seam_edits_pairs")
    assert len(pairs) == 256
    for r in pairs:
        g, a, b, m = [r[k] for k in ("group", "arm", "control", "metric")]
        assert t[g, a][m] - t[g, b][m] == r["sum"]
        if g == "all":
            assert r["groups"] == 325
            assert r["delta_ppm"] == 2000 * r["sum"]
        if m in (
            "valid",
            "panels",
            "stitches",
            "both",
            "incidence",
            "oriented",
            "exact",
            "complete",
            "named",
        ):
            assert r["higher"] - r["lower"] == r["sum"]
    for r in records("seam_edits_split"):
        if not r["changed"]:
            assert not any(v for k, v in r.items() if k.endswith(("_higher", "_lower")))
    (gate,) = records("seam_edits_gate")
    n = t["novel", "joint"]["incidence"]
    assert gate["novel"] == int(n >= 2 + t["novel", "height"]["incidence"])
    assert gate["edge"] == int(n > t["novel", "edge"]["incidence"])
    assert gate["program"] == int(
        t["all", "joint"]["named"] >= t["all", "late"]["named"]
    )
    assert gate["order"] == int(
        t["all", "joint"]["oriented"] >= t["all", "height"]["oriented"] - 5
    )
    assert (
        gate["advance"]
        == gate["novel"] * gate["edge"] * gate["program"] * gate["order"]
    )
