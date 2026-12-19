from tests.test_plan_evidence_tables import read


def test_assignment_strata():
    rows = {(v["support"], v["seed"], v["stratum"]): v for v in read("typedgap_scores")}
    base = {
        (v["support"], v["seed"]): v
        for v in read("permit_scores")
        if v["arm"] == "original"
    }
    assert len(rows) == 27 and len(base) == 9
    for (tag, seed), b in base.items():
        z = rows[tag, seed, "all"]
        assert z["complete"] == b["complete"] and z["n"] == b["n"]
        for k in z.keys() - {"support", "seed", "stratum"}:
            assert z[k] == rows[tag, seed, "ordered"][k] + rows[tag, seed, "other"][k]
        assert rows[tag, seed, "ordered"]["n"] == z["oriented"]
    for v in rows.values():
        assert v["n"] == v["panels"] + v["stitches"] + v["both"]
        assert v["both"] == v["partners"] + v["incidence"]
        gap = v["panel"] + v["edge"] + v["tied"] + v["limited"]
        assert v["incidence"] == gap + v["complete"]
        assert (
            gap
            >= v["preimage"]
            >= v["arbitrary"]
            >= v["cyclic"]
            >= v["exchange"]
            >= v["shift"]
        )
        assert v["cyclic"] >= v["kind"] >= v["side"] >= v["full"]


def test_count_balanced_score_pairs():
    scores = {(v["support"], v["method"]): v for v in read("countbal_scores")}
    effects = read("countbal_effects")
    assert len(scores) == 18 and len(effects) == 120
    for r in effects:
        k = r["metric"]
        z = scores[r["support"], r["method"]]
        b = scores[r["support"], r["control"]]
        assert z["n"] == b["n"] == r["n"]
        assert z[k] - b[k] == r["gain"] - r["loss"]
        assert r["gain"] + r["loss"] <= r["n"]
    for v in scores.values():
        assert (
            v["valid"]
            >= max(v["panels"], v["stitches"])
            >= v["both"]
            >= v["incidence"]
            >= v["oriented"]
            >= v["exact"]
        )
        assert v["oriented"] >= v["kind"] >= v["donor"] >= v["full"]
    prior = [r for r in read("switchmargin_scores") if r["method"].startswith("base_")]
    assert len(prior) == 9
    for r in prior:
        assert scores[r["support"], r["method"]] == r
    for row in read("typedgap_scores"):
        if row["seed"] == 1212 and row["stratum"] == "all":
            for k in ("n", "both", "incidence", "oriented", "exact"):
                assert row[k] == scores[row["support"], "base_typed"][k]


def test_count_exposure_recovers_full_population():
    rows = read("countfreq_scores")
    index = {(v["support"], v["label"], v["method"]): v for v in rows}
    assert len(rows) == len(index)
    for total in read("countbal_scores"):
        tag, k = total["support"], total["method"]
        group = [r for r in rows if (r["support"], r["method"]) == (tag, k)]
        for f in ("n", "valid", "both", "incidence", "oriented", "full"):
            assert total[f] == sum(x[f] for x in group)
        assert (
            sum(r["p_under"] + r["p_over"] for r in group)
            == total["valid"] - total["panels"]
        )
        assert (
            sum(r["s_under"] + r["s_over"] for r in group)
            == total["valid"] - total["stitches"]
        )
        for r in group:
            assert r["missing"] + r["up"] + r["down"] == r["valid"]
            if k.startswith("base_"):
                continue
            b = index[tag, r["label"], "base_" + k]
            assert b["n"] == r["n"]
            for col in r:
                if col.endswith("_gain"):
                    f = col.removesuffix("_gain")
                    assert r[col] - r[f + "_loss"] == r[f] - b[f]
