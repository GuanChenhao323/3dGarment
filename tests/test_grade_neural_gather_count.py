from experiments.structure.grade_neural_gather_count import ARMS, gate


def test_gate():
    z = {
        (g, k): {"sides": 70, "amounts": 2} for k in ARMS for g in ("all", "separated")
    }
    s = z["separated", "supplied"]
    s.update(new_directed=34, sides=104)
    assert gate(z)["learn"]
    s.update(new_directed=33)
    assert not gate(z)["learn"]
    s.update(new_directed=34)
    z["separated", "mode"]["sides"] = 75
    assert gate(z)["draw"] and not gate(z)["learn"]
    z["all", "mode"]["amounts"] = 1
    assert gate(z)["learn"] and not gate(z)["draw"]
