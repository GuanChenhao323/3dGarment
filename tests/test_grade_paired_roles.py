from experiments.structure import grade_paired_roles as grade


def test_gate_keeps_numerical_programs():
    a = {k: {"sides": 10, "amounts": 4} for k in grade.ARMS}
    a["paired"]["sides"] = 15
    t = {"all": a, "separated": {k: dict(v) for k, v in a.items()}}
    assert grade.gate(t, 1)["advance"] == 1
    assert not grade.gate(t, 0)["advance"]
    a["independent"]["sides"] = 15
    assert not grade.gate(t, 1)["controls"]
    a["independent"]["sides"] = 14
    a["ce"]["amounts"] = 5
    assert not grade.gate(t, 1)["amounts"]
    t["separated"]["paired"]["sides"] = 9
    assert not grade.gate(t, 1)["separated"]
