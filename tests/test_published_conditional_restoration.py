from tests.test_plan_evidence_tables import SIZES, read


def test_conditional_baselines():
    old = {(r["support"], r["method"]): r for r in read("gprotect_scores")}
    rows = read("condrestore_scores")
    assert len(rows) == 5 * len(SIZES)
    for x in rows:
        tag = x["support"]
        assert x["n"] == SIZES[tag]
        if x["method"] in ("protect", "free", "restore"):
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


def test_conditional_pairs():
    scores = {(r["support"], r["method"]): r for r in read("condrestore_scores")}
    pairs = {
        (r["support"], r["method"], r["control"], r["metric"]): r
        for r in read("condrestore_pairs")
    }
    assert len(pairs) == 455
    for (t, m, c, k), r in pairs.items():
        assert r["n"] == r["higher"] + r["lower"] + r["same"] == SIZES[t]
        diff = scores[t, m][k] - scores[t, c][k]
        if k in ("f1_ppm", "iou_ppm"):
            assert abs(diff - r["delta_ppm"]) <= 1
        else:
            assert abs(diff * 1e6 / r["n"] - r["delta_ppm"]) <= 0.501
    for r in read("condrestore_switches"):
        if r["support"] in ("all", "unseen"):
            for k in ("verified", "complete", "joint", "t2", "t1_fail"):
                p = pairs[r["support"], r["method"], r["control"], k]
                assert (p["higher"], p["lower"]) == (r[k + "_gain"], r[k + "_loss"])
    for r in read("condrestore_clusters"):
        assert r["groups"] == 325 and r["n"] == 500
        assert (
            r["delta_ppm"]
            == pairs["all", r["method"], r["control"], r["metric"]]["delta_ppm"]
        )


def test_conditional_audit():
    exact = {r["support"]: r for r in read("ramount_scores") if r["method"] == "exact"}
    rows = read("condrestore_audit")
    assert len(rows) == 3
    for row in rows:
        prior = exact[row["support"]]
        for name in ("n", "verified", "other_bad", "t1_fail"):
            assert (
                row[
                    {"other_bad": "other_errors", "t1_fail": "also_cut"}.get(name, name)
                ]
                == prior[name]
            )
        assert (
            sum(
                row[k]
                for k in ("invalid", "incomplete", "length", "cut", "other", "verified")
            )
            == row["n"]
        )
        assert prior["complete"] + row["incomplete"] == row["n"]
        for metric in ("joint", "verified"):
            for k in ("blind", "exact", "protected"):
                key = k + "_" + metric
                assert row[key + "_both"] + row[key + "_loss"] == row["mode_" + metric]
                if k == "exact":
                    assert row[key + "_both"] + row[key + "_gain"] == prior[metric]


def test_conditional_switches():
    prior = {
        r["support"]: r for r in read("gprotect_switches") if r["method"] == "restore"
    }
    ix = {(r["method"], r["support"]): r for r in read("condrestore_switches")}
    assert len(ix) == 10
    for (m, t), r in ix.items():
        assert r["restored"] == prior[t]["switches"]
        assert r["matched"] == prior[t]["matched"]
        assert r["true_sites"] == prior[t]["true_sites"]
        assert r["touched"] <= r["changed"] <= r["restored"]
        assert r["true_changed"] <= r["true_sites"] <= r["matched"]
        for f in ("true", "amount"):
            assert r[f + "_before"] + r[f + "_gain"] == r[f + "_after"] + r[f + "_loss"]
        if t == "all":
            for k, v in r.items():
                if isinstance(v, int):
                    assert v == ix[m, "complete"][k] + ix[m, "incomplete"][k]
            assert r["true_design"] == ix[m, "exposed"]["n"]
