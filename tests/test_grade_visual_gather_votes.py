from grade_visual_gather_votes import METHODS, gate


def test_recovery_threshold_and_paired_controls():
    def make():
        metrics = dict.fromkeys(
            ("other", "joint", "verified", "full_rule", "iou_ppm", "f1_ppm"), 0
        )
        return {
            "available": 1,
            "nonmodal": 1,
            "scores": {m: {**metrics} for m in METHODS},
        }

    rows = [make() for _ in range(5)]
    rows[0]["scores"]["image"].update(joint=1, verified=1, other=1, full_rule=1)
    assert gate(rows)["advance"] and not gate(rows)["redirect"]
    rows[0]["scores"]["rotated"].update(joint=1, other=1)
    assert not gate(rows)["advance"]
    rows[1]["scores"]["emitted"].update(full_rule=1)
    assert gate(rows)["redirect"]
    rows[0]["scores"]["rotated"].update(joint=0, other=0)
    rows[0]["scores"]["emitted"]["f1_ppm"] = 25001
    assert not gate(rows)["advance"]
