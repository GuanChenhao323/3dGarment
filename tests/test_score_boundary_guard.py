from score_boundary_guard import STAGES, outcomes


def test_count_addresses_once_even_with_multiple_formats():
    values = {k: [2.0, 2.0, 2.0] for k in STAGES}
    values["mesh25"] = [3.5, 3.0, 4.0]
    values["metric"] = [3.3, 2.0, 2.0]
    stats = {
        "verified": 1,
        "t2": 1,
        "valid": 1,
        "matched": 3,
        "iou_ppm": 1,
        "f1_ppm": 1,
        "cd_um": 0,
        "t1_fail": 0,
        "over": 0,
    }
    v, b = outcomes(values, stats, {0, 1})
    assert v["joint"] == 2 and b == [0, 2]
    assert v["fixed"] == v["harmed"] == 1 and v["retained"] == 0
    assert v["analytic"] == 0 and v["metric"] == 1
