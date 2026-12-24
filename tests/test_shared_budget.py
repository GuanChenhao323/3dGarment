from experiments.structure import grade_shared_budget as g


def test_gate_needs_both_baselines():
    assert g.src.ARMS == ("free", "independent", "shared")
    assert g.PAIRS[0] == ("shared", "independent")
    v = {
        "signed_verified": 20,
        "signed_joint": 18,
        "t1_fail": 4,
        "iou_ppm": 12000000,
        "f1_ppm": 13000000,
    }
    a = {**v, "signed_verified": 21, "signed_joint": 19, "iou_ppm": 11950000}
    q = {"shared": a, "free": v, "independent": v}
    assert g.decision(q, 50)
    for arm in ("free", "independent"):
        for k, x in (
            ("signed_verified", 21),
            ("signed_joint", 19),
            ("t1_fail", 3),
            ("iou_ppm", 12000001),
            ("f1_ppm", 13050001),
        ):
            assert not g.decision({**q, arm: {**v, k: x}}, 50)
