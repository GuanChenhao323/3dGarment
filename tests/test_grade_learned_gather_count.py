from experiments.structure.grade_learned_gather_count import ARMS, gate


def test_construction_requires_complete_amounts():
    z = {
        g: {a: {"count": 77, "sides": 70, "amounts": 2} for a in ARMS}
        for g in ("all", "separated")
    }
    s = z["separated"]
    s["aligned"].update(count=82, sides=75)
    assert gate(z) == {"count_gain": 1, "aligned_gain": 1, "amount": 0, "draw": 0}
    s["aligned"]["amounts"] = 3
    assert gate(z)["draw"]
    s["context"]["sides"] = 75
    assert not gate(z)["aligned_gain"]
    z["all"]["aligned"]["sides"] = 69
    assert not gate(z)["draw"]
