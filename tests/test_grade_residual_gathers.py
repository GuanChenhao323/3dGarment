from experiments.structure import grade_residual_gathers as g


def test_decide_execution_separately():
    rows = {
        k: {"method": k, "support": "all", "full_rule": 90, "eligible": 4}
        for k in g.METHODS
    }
    rows["joint"]["full_rule"] = 95
    assert g.decision(rows.values()) == {"pass_reader": 1, "test_drawing": 0}
    rows["marginal"]["full_rule"] = 95
    rows["program"]["eligible"] = 5
    assert g.decision(rows.values()) == {"pass_reader": 0, "test_drawing": 1}
    rows["marginal"]["full_rule"] = 89
    rows["joint"]["full_rule"] = 94
    assert not g.decision(rows.values())["pass_reader"]
