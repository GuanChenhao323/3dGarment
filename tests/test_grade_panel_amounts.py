from experiments.structure import grade_panel_amounts as g


def test_hidden_call_boundary():
    t = [[0, 0, 1.1, 100], [1, 0, 1.6, 100]]
    commands = {k: [["gather", 0, 1.1]] * 2 for k in g.ARMS}
    ok, errors = g.diagnose(t, [0, 0], commands)
    assert not ok and errors["post"][0] == [1, 0] and errors["panel"][1][1] > 3
    assert g.diagnose(t, [0, 1], commands)[0]
    assert g.diagnose([], [], commands)[0]


def test_decision():
    a = {
        k: {"sides": 70, "feasible": 63, "amounts": v}
        for k, v in zip(g.ARMS, [2, 3, 6, 7], strict=True)
    }
    d = {"all": a, "separated": a}
    assert g.gate(d)["advance"] and not g.gate(d)["resolve"]
    a["panel"]["feasible"] = 62
    a["post"]["amounts"] = 7
    assert g.gate(d)["resolve"] and not g.gate(d)["advance"]
