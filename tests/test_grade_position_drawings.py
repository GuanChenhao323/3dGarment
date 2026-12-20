from experiments.structure.grade_position_drawings import CONTROLS, decision, evaluate


def test_keep_failed_drawing():
    record = {"drawing": {"status": "invalid"}, "rejection": "invalid"}
    scores, proof = evaluate(record, {}, False)
    assert set(scores) == set(CONTROLS)
    assert proof == {"rejection": "invalid"}
    for r in scores.values():
        assert r["generation_rejected"] == 1 and sum(r.values()) == 1


def test_joint_and_fidelity_required():
    before = {"joint": 8, "verified": 10, "iou_ppm": 710000, "f1_ppm": 720000}
    after = dict(before, verified=12, joint=7, iou_ppm=704999)
    s = {("all", "source", "program"): before, ("all", "roles", "program"): after}
    assert decision(s) == {"verification_gain": 1, "joint_retained": 0, "fidelity": 0}
    after.update(joint=8, iou_ppm=705000)
    assert all(decision(s).values())
