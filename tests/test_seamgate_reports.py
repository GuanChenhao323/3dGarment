from tests.test_plan_evidence_tables import read


def test_anchor_stages():
    scores = {(r["support"], r["method"]): r for r in read("seamgate_scores")}
    panels = {(r["support"], r["method"]): r for r in read("seamgate_rosters")}
    assert len(scores) == 18 and panels.keys() == scores.keys()
    for (tag, k), z in scores.items():
        r = panels[tag, k]
        assert r["n"] == z["n"] == z["valid"] + r["failed"]
        assert r["local"] + r["fixed_set"] == r["final"] + r["lost_set"]
        assert r["missing"] - r["restored"] + r["dropped"] == r["after_missing"]
        assert r["extra"] - r["removed"] + r["inserted"] == r["after_extra"]
        assert r["final"] <= z["panels"]
        assert (
            r["wrong_graph_right_names"] + r["wrong_graph_wrong_names"]
            == z["n"] - z["incidence"]
        )
        assert (
            r["final"] + r["right_graph_wrong_names"]
            == z["incidence"] + r["wrong_graph_right_names"]
        )
        assert r["local"] >= r["lost_set"] and r["final"] >= r["fixed_set"]
        assert (
            z["valid"]
            >= z["both"]
            >= z["incidence"]
            >= z["oriented"]
            >= z["kind"]
            >= z["donor"]
            >= z["full"]
        )
        assert z["oriented"] >= z["exact"]
        assert panels[tag, "typed"]["target"] == r["target"]
    prior = [r for r in read("countbal_scores") if r["method"].startswith("base_")]
    assert len(prior) == 9
    for r in prior:
        assert scores[r["support"], r["method"]] == r
    effects = read("seamgate_effects")
    assert len(effects) == 120
    for r in effects:
        f = r["metric"]
        assert (
            r["gain"] - r["loss"]
            == scores[r["support"], r["method"]][f]
            - scores[r["support"], r["control"]][f]
        )
        assert r["gain"] + r["loss"] <= r["n"]


def test_frozen_gate_and_graph_agreement():
    scores = {(r["support"], r["method"]): r for r in read("seamgate_rosters")}
    for z in read("realized_scores"):
        if z["seed"] != 1212:
            continue
        r = scores[z["support"], "base_" + z["arm"]]
        assert z["roster"] == r["wrong_graph_wrong_names"]
