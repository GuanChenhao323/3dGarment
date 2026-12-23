from experiments.structure import grade_beam_bundle as g


def test_no_advancement_for_occupancy_alone():
    a = {m: {"first_exact": 187, "first_amount": 75, "unknown": 0} for m in g.ARMS}
    b = {m: {"support": v} for m, v in zip(g.ARMS, (8, 9, 9), strict=True)}
    assert not g.gate(a, b)
    b["bundle"]["support"] = 10
    assert g.gate(a, b)
    a["bundle"]["first_amount"] = 74
    assert not g.gate(a, b)
    a["bundle"]["first_amount"] = 75
    b["refill"]["support"] = 10
    assert not g.gate(a, b)
