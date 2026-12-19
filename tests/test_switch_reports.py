from tests.test_plan_evidence_tables import read


def test_switch_reader_oracles_and_denominators():
    prior = {(z["arm"], z["stage"]): z for z in read("portreach_scores")}
    rows = {(z["arm"], z["stage"], z["reader"]): z for z in read("switchread_scores")}
    assert len(rows) == 128 and len(prior) == 16
    for (a, s, k), v in rows.items():
        cap = prior[a, s]
        assert v["order"] == cap["oriented"]
        assert v["n"] == cap["n"] == 42
        assert 0 <= v["full"] <= v["role"] <= v["kind"] <= v["order"]
        assert v["full"] <= cap["feasible"]
        if k == "original":
            assert v["role"] == cap["role"] and v["full"] == cap["emitted"]
        for f in ("order", "kind", "role", "full"):
            assert v[f] <= rows["union", s, k][f] and v[f] <= rows[a, s, "any"][f]
            vals = [
                rows[a, stage, k][f] for stage in ("base", "four", "single", "double")
            ]
            assert vals == sorted(vals)
        if k == "median":
            assert v["full"] <= cap["reassigned"]
            assert v["role"] == rows[a, s, "joint"]["role"]


def test_reach_agrees_with_candidate_bank():
    scores = read("portedit_scores")
    source = {(v["arm"], v["method"]): v for v in scores if v["support"] == "novel"}
    for z in read("portreach_scores"):
        if z["arm"] != "union" and z["stage"] in ("base", "four"):
            v = source[z["arm"], "base" if z["stage"] == "base" else "pool_sum"]
            assert z["proposals"] == v["size"]
            for f in ("both", "incidence", "oriented", "exact"):
                assert z[f] == v[f]
            assert z["emitted"] == v["ordered"]
