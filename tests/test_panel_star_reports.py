from tests.test_plan_evidence_tables import read


def test_matched_alternatives():
    realized = {(r["support"], r["arm"], r["seed"]): r for r in read("realized_scores")}
    results = read("matchededit_scores")
    for r in results:
        old = realized[r["support"], r["arm"], r["seed"]]
        assert r["errors"] == old["miss"] <= r["n"] == old["n"]
        assert r["terms"] >= r["errors"] + r["multi"]
        assert r["errors"] >= r["pooled"] >= r["matched"]
        for key in ("matched", "pooled"):
            assert r[key] >= max(r[key + "_win"], r[key + "_shift"])
            assert (
                r[key + "_win"] - r[key + "_shift"]
                == r[key + "_gain"] - r[key + "_loss"]
            )
    types = read("matchededit_types")
    for tag in ("all", "novel", "unseen"):
        for arm in ("typed", "shuffled", "marginal"):
            for view in ("whole", "parts"):
                by_seed = [
                    r
                    for r in results
                    if (r["support"], r["arm"], r["view"]) == (tag, arm, view)
                ]
                by_type = [
                    r
                    for r in types
                    if (r["support"], r["arm"], r["view"]) == (tag, arm, view)
                ]
                assert len(by_seed) == len(by_type) == 3
                for k in set(by_seed[0]) - {"seed", "support", "n", "arm", "view"}:
                    assert sum(z[k] for z in by_seed) == sum(z[k] for z in by_type)


def test_preserve_whole_results_and_local_denominators():
    old = {(r["support"], r["seed"], r["reader"]): r for r in read("intdraw_scores")}
    rows = read("panelstar_scores")
    index = {(r["support"], r["seed"], r["reader"], r["subset"]): r for r in rows}
    assert len(index) == len(rows) == 90
    for (tag, seed, k, subset), r in index.items():
        original = index[tag, seed, "original", subset]
        prior = old[tag, seed, k]
        assert r["joint"] == prior["joint"] <= r["n"] == prior["n"]
        assert (
            r["target"] == original["target"] and r["eligible"] == original["eligible"]
        )
        assert (
            r["target"]
            >= r["initial"]
            >= r["stable"]
            >= r["requests"]
            >= r["reference"]
            >= r["self_ok"]
            >= r["passed"]
        )
        assert r["stable"] >= r["geometry"] >= r["passed"]
        assert original["passed"] - r["passed"] == r["gain"] - r["loss"]
        if k != "m_mode":
            assert r["initial"] == original["initial"]
        if subset == "directed":
            if k == "equal":
                assert not r["requests"]
            for f in (
                "target",
                "initial",
                "stable",
                "requests",
                "reference",
                "self_ok",
                "passed",
                "geometry",
                "gain",
                "loss",
            ):
                assert r[f] <= index[tag, seed, k, "panels"][f]
    effects = read("panelstar_effects")
    assert len(effects) == 48
    for r in effects:
        assert r["lo_ppm"] <= r["hi_ppm"] and r["group_lo"] <= r["group_hi"]
        assert (
            r["target"]
            == index[r["support"], 1212, r["control"], r["subset"]]["target"]
        )
