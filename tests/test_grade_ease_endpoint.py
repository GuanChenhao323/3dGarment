from grade_ease_endpoint import decide


def test_original_guardrails():
    b = {
        "fixed_verified": 3,
        "verified": 5,
        "joint": 2,
        "solver_failed": 0,
        "t1_fail": 1,
        "iou_ppm": 4500000,
        "f1_ppm": 3500000,
    }
    v = {**b, "fixed_verified": 4}
    assert decide(b, b, 5) == 0
    assert decide({**v, "iou_ppm": 4490000}, b, 5) == 1
    for k, x in (
        ("solver_failed", 1),
        ("t1_fail", 2),
        ("verified", 4),
        ("joint", 1),
        ("iou_ppm", 4489999),
        ("f1_ppm", 3489999),
    ):
        assert decide({**v, k: x}, b, 5) == 0
