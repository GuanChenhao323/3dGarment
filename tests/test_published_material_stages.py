from tests.test_plan_evidence_tables import read


def test_material_fixed_addresses():
    control = next(
        z
        for z in read("curve_assignment_scores")
        if z["support"] == "all" and z["method"] == "free"
    )
    rows = read("mstage_lengths")
    ix = {(r["support"], r["method"], r["stage"]): r for r in rows}
    assert len(ix) == 96
    assert ix["all", "free", "final"]["passed"] == control["matched"] - control["over"]
    designs = read("mstage_designs")
    assert len(designs) == 12
    for d in designs:
        assert (
            d["n"],
            d["generated"],
            d["targets"],
            d["matched"],
            d["complete"],
        ) == tuple(
            control[k] for k in ("n", "requests", "seams", "matched", "complete")
        )
        assert 0 <= d["full"] <= d["complete"]
    for (tag, m, s), r in ix.items():
        prior = {"ideal": "ideal", "closed": "ideal", "final": "closed"}[s]
        old = ix[tag, m, prior]
        assert r["passed"] == old["passed"] + r["gain"] - r["loss"]
        assert r["matched"] == old["matched"] == ix[tag, "free", "ideal"]["matched"]
        assert r["passed"] <= r["matched"] and r["covered"] <= r["matched"]
        if tag in ("all", "changed"):
            subset = (
                ("seam_equal", "ease", "gather")
                if tag == "all"
                else ("presence", "direction", "amount")
            )
            for k in ("matched", "covered", "passed", "gain", "loss"):
                assert r[k] == sum(ix[t, m, s][k] for t in subset)
    pairs = read("mstage_pairs")
    assert len(pairs) == 72
    for r in pairs:
        t, s = r["support"], r["stage"]
        assert r["both"] + r["gain"] == ix[t, "declared", s]["passed"]
        assert r["both"] + r["loss"] == ix[t, r["control"], s]["passed"]
        assert r["both"] + r["loss"] + r["gain"] <= r["matched"]
        assert r["design_gain"] + r["design_loss"] <= ix[t, "declared", s]["designs"]
