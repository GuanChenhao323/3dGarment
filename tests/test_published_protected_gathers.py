from tests.test_plan_evidence_tables import SIZES, read


def test_protected_baselines():
    old = {(r["support"], r["method"]): r for r in read("mchoice_scores")}
    rows = read("gprotect_scores")
    assert len(rows) == 5 * len(SIZES)
    for x in rows:
        tag = x["support"]
        assert x["n"] == SIZES[tag]
        if x["method"] in ("declared", "free", "median"):
            assert old[tag, x["method"]] == x
        for k in ("incidence", "exact", "oriented", "seams"):
            assert x[k] == old[tag, "free"][k]
        assert x["n"] == sum(
            x[k]
            for k in (
                "valid",
                "generation_rejected",
                "relation_rejected",
                "solver_failed",
            )
        )
        assert x["joint"] <= x["verified"] <= x["strict"] <= x["complete"] <= x["valid"]
        assert (
            x["joint"]
            <= x["verified_rule"]
            <= x["full_rule"]
            <= x["full_side"]
            <= x["full_kind"]
        )


def test_protected_exposures():
    rows = read("gprotect_switches")
    ix = {(r["method"], r["control"], r["support"]): r for r in rows}
    assert len(ix) == 15
    audit = next(
        r
        for r in read("mcheck_bands")
        if r["support"] == "removed" and r["lower_pct"] == 90
    )
    restore = ix["restore", "declared", "all"]
    assert (restore["matched"], restore["true_sites"]) == (audit["n"], audit["actual"])
    for x in rows:
        m, c, t = [x[k] for k in ("method", "control", "support")]
        assert x["true_design"] <= x["matched_design"] <= x["touched"] <= x["n"]
        assert x["true_sites"] <= x["matched"] <= x["switches"]
        assert (
            x["donor_before"] <= x["true_sites"] and x["donor_after"] <= x["true_sites"]
        )
        assert x["true_before"] + x["true_gain"] == x["true_after"] + x["true_loss"]
        assert x["local_gain"] + x["local_loss"] <= x["matched"]
        if t == "all":
            for k, v in x.items():
                if isinstance(v, int):
                    assert v == ix[m, c, "complete"][k] + ix[m, c, "incomplete"][k]
            assert x["true_design"] == ix[m, c, "exposed"]["n"]
        if c == "restore":
            assert x["donor_after"] == 0
        if m == "restore":
            assert x["donor_before"] == 0
        if m == "protect" and c == "declared" and t != "exposed":
            for k in (
                "switches",
                "matched",
                "true_sites",
                "donor_before",
                "donor_after",
            ):
                assert (
                    x[k]
                    == ix["restore", "declared", t][k] + ix["protect", "restore", t][k]
                )


def test_protected_pairs():
    scores = {(r["support"], r["method"]): r for r in read("gprotect_scores")}
    pairs = {
        (r["support"], r["method"], r["control"], r["metric"]): r
        for r in read("gprotect_pairs")
    }
    assert len(pairs) == 455
    for (t, m, c, k), r in pairs.items():
        assert r["n"] == r["higher"] + r["lower"] + r["same"] == SIZES[t]
        diff = scores[t, m][k] - scores[t, c][k]
        if k in ("f1_ppm", "iou_ppm"):
            assert abs(diff - r["delta_ppm"]) <= 1
        else:
            assert abs(diff * 1e6 / r["n"] - r["delta_ppm"]) <= 0.501
    for r in read("gprotect_switches"):
        if r["support"] in ("all", "unseen"):
            for k in ("verified", "complete", "joint", "t2", "t1_fail"):
                p = pairs[r["support"], r["method"], r["control"], k]
                assert (p["higher"], p["lower"]) == (r[k + "_gain"], r[k + "_loss"])
    for r in read("gprotect_clusters"):
        assert r["groups"] == 325 and r["n"] == 500
        assert (
            r["delta_ppm"]
            == pairs["all", r["method"], r["control"], r["metric"]]["delta_ppm"]
        )
