from tests.test_plan_evidence_tables import read


def test_reserve_tables():
    rows = read("reserve_scores")
    scores = {(x["policy"], x["mode"]): x for x in rows}
    old = {x["method"]: x for x in read("carc_scores")}
    status = {(x["policy"], x["mode"]): x for x in read("reserve_status")}
    assert len(rows) == len(scores) == 12 and len(status) == 8
    for (k, m), r in scores.items():
        assert r["n"] == 500 and r["joint"] <= min(
            r["own"], r["full_rule"], r["verified"]
        )
        assert r["verified"] <= min(r["t2"], r["complete"])
        for f in (
            "matched",
            "complete",
            "full_rule",
            "kind",
            "side",
            "correct",
            "own",
            "generation_rejected",
            "no_match",
        ):
            assert r[f] == old[k][f]
        if m == "original":
            assert all(r[f] == v for f, v in old[k].items() if f != "method")
        else:
            s = status[k, m]
            assert s["rejected"] == r["generation_rejected"]
            assert s["inside"] + s["stationary"] + s["guard"] + s["changed"] == r["own"]
            assert s["rejected"] + s["ineligible"] + r["own"] == r["n"]
    effects = read("reserve_effects")
    assert (
        len(effects)
        == len({(x["policy"], x["method"], x["control"], x["metric"]) for x in effects})
        == 48
    )
    for x in effects:
        k, a, b, f = x["policy"], x["method"], x["control"], x["metric"]
        net = scores[k, a][f] - scores[k, b][f]
        assert net == x["gain"] - x["loss"]
        assert net * 2000 == x["ppm"] and x["lo"] <= x["ppm"] <= x["hi"]
        if b == "original":
            assert x["gain"] + x["loss"] <= status[k, a]["changed"]
