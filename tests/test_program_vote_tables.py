from tests.test_degree_forest_tables import records


def test_cohort_and_fallback():
    support = records("program_vote_support")
    assert [r["n"] for r in support] == [26, 258, 6, 210]
    assert (
        support[-1]["whole_vs_marginal"] == 78
        and support[-1]["whole_vs_sum"] == support[-1]["whole_over_sum"] == 22
    )
    rows = records("program_vote_scores")
    t = {(r["method"], r["support"]): r for r in rows}
    assert len(t) == 25
    for k in ("marginal", "sum", "whole", "lookup", "independent"):
        a = t[k, "all"]
        assert a["n"] == 500 and a["joint"] <= min(a["verified"], a["full_rule"])
        for f in a:
            if f not in ("method", "support", "iou_ppm", "f1_ppm"):
                assert a[f] == sum(t[k, u["support"]][f] for u in support)
        if k != "independent":
            assert t[k, "unseen"]["complete"] == t[k, "unseen"]["affected"] == 0
            assert a["complete"] == 141
    for k, m in (("lookup", "geometry_procedure"), ("independent", "program_emitted")):
        base = next(x for x in records("paired8_lookup_scores") if x["method"] == m)
        assert all(
            v == base[f] for f, v in t[k, "all"].items() if f in base and f != "method"
        )


def test_objectives_and_sparse_changes():
    r = {
        x["method"]: x for x in records("program_vote_scores") if x["support"] == "all"
    }
    p = {(x["control"], x["metric"]): x for x in records("program_vote_pairs")}
    assert len(p) == 20
    for (k, m), x in p.items():
        assert x["gain"] - x["loss"] == r["whole"][m] - r[k][m]
        assert x["delta_ppm"] == 2000 * (x["gain"] - x["loss"]) and x["groups"] == 325
    assert p["lookup", "joint"]["gain"] == 7 and p["lookup", "joint"]["loss"] == 0
    assert p["lookup", "joint"]["group_sign_ppm"] == 31250
    assert p["sum", "joint"]["gain"] == p["sum", "joint"]["loss"] == 0
    assert p["marginal", "joint"]["gain"] == p["sum", "full_rule"]["gain"] == 1
