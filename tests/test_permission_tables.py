from tests.test_plan_evidence_tables import read


def test_confusions_are_existing_exclusive_panels():
    prior = {
        (r["support"], r["seed"], r["truth"]): r["exclusive"]
        for r in read("panelkind_pairs")
        if {r["truth"], r["pred"]} == {"gather", "ease"}
    }
    for r in read("easeflip_scores"):
        assert r["panels"] == prior.pop((r["support"], r["seed"], r["truth"]))
        assert (
            r["seams"]
            == r["both"] + r["neither"] + r["only_prediction"] + r["only_reference"]
        )
        assert r["seams"] >= r["priority"] >= max(r["only_prediction"], r["disjoint"])
        assert r["disjoint"] >= r["gap"]
    assert not prior


def test_unchanged_drawings_and_permission_partition():
    old = {
        (r["support"], r["seed"]): r
        for r in read("intdraw_scores")
        if r["reader"] == "original"
    }
    scores = {(r["support"], r["seed"], r["arm"]): r for r in read("permit_scores")}
    effects = {(r["support"], r["seed"], r["arm"]): r for r in read("permit_changes")}
    assert len(old) == 9 and len(scores) == len(effects) == 36
    for (tag, seed, k), z in scores.items():
        base = scores[tag, seed, "original"]
        e = effects[tag, seed, k]
        if k == "original":
            for f, v in z.items():
                if f in old[tag, seed]:
                    actual = (
                        round(v / z["n"]) if f in ("iou_ppm", "f1_ppm", "cd_um") else v
                    )
                    assert actual == old[tag, seed][f]
        assert z["target"] == base["target"] >= z["kind"] >= z["side"] >= z["three"]
        assert z["three"] == z["ease_hits"] + z["gather_hits"]
        assert (
            z["valid"]
            + z["generation_rejected"]
            + z["relation_rejected"]
            + z["solver_failed"]
            == z["n"]
        )
        assert z["peak_um"] <= 10000
        assert z["changed"] <= min(z["n"], z["switched"])
        assert (
            z["over"] + z["fixed"] - z["harmed"]
            == base["over"] + base["fixed"] - base["harmed"]
        )
        for name in (
            "kind",
            "side",
            "three",
            "full_rule",
            "verified",
            "joint",
            "exact_joint",
            "t1_fail",
        ):
            assert z[name] - base[name] == e[name + "_gain"] - e[name + "_loss"]
        for name in ("kind", "side", "three"):
            assert z[name] - base[name] == e[name + "_positive"] - e[name + "_negative"]
            assert e[name + "_better"] + e[name + "_worse"] <= z["switched"]
        if k == "always":
            for f in ("switched", "kind", "side", "three"):
                assert (
                    z[f] + base[f]
                    == scores[tag, seed, "length"][f]
                    + scores[tag, seed, "complement"][f]
                )
