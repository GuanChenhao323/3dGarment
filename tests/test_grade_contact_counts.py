from experiments.structure import grade_contact_counts as m


def test_gate():
    index = {
        (g, b, p): {"sewn": 10, "program": 3}
        for g in ("all", "unseen", "unsupported")
        for b in m.vote.BANKS
        for p in m.POLICIES
    }
    index[("all", *m.PRIMARY)]["sewn"] = 15
    assert m.decision(index)["advance"]
    index[("unsupported", *m.PRIMARY)]["sewn"] = 0
    assert not m.decision(index)["advance"]
    index[("unsupported", *m.PRIMARY)]["sewn"] = 1
    index["all", "degree", "parts"]["sewn"] = 11
    assert not m.decision(index)["gain5"]
    index["unseen", "distinct", "first"]["sewn"] = 11
    assert not m.decision(index)["unseen"]
    index["all", "distinct", "vote"]["program"] = 4
    assert not m.decision(index)["program"]
