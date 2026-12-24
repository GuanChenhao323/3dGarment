from experiments.structure import grade_panel_extent as g


def test_gate_needs_both_controls_and_both_signed_scores():
    free = {
        "complete": 30,
        "signed_verified": 21,
        "signed_joint": 18,
        "t1_fail": 4,
        "iou_ppm": 12300000,
        "f1_ppm": 14500000,
    }
    relative = {**free, "complete": 32, "signed_verified": 22, "signed_joint": 19}
    s = {"free": free, "solo": {**free, "complete": 31}, "relative": relative}
    assert g.decision(s, 50)
    for field, val in (
        ("complete", 31),
        ("signed_joint", 18),
        ("signed_verified", 21),
        ("t1_fail", 5),
        ("iou_ppm", 12249999),
        ("f1_ppm", 14449999),
    ):
        assert not g.decision({**s, "relative": {**relative, field: val}}, 50)
    assert not g.decision({**s, "solo": {**free, "complete": 33}}, 50)


def test_training_modes_are_the_only_candidates():
    assert g.src.ARMS == ("free", "solo", "relative")
    assert g.PAIRS[0] == ("relative", "solo")
    assert len(g.PAIRS) == 3
