from experiments.structure import grade_height_controls as m


def test_supervision_thresholds():
    totals = {("all", k): {"oriented": 17} for k in m.ARMS}
    pairs = [{"group": "all", "control": "marginal", "metric": "oriented", "lo": 0}]
    totals["all", "height"]["oriented"] = 18
    assert not m.decision(totals, pairs)["benefit"]
    pairs[0]["lo"] = 1
    assert m.decision(totals, pairs)["benefit"]
    totals["all", "shuffled"]["oriented"] = 18
    assert not m.decision(totals, pairs)["benefit"]
