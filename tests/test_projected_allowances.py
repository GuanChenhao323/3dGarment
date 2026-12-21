from experiments.structure import grade_projected_allowances as grade


def test_projection_criteria():
    rows = [
        {
            "support": "all",
            "method": "anonymous",
            "control": c,
            "metric": k,
            "rise": 5,
            "fall": 0,
            "lo_ppm": 1,
            "leave_min": 1,
            "delta_ppm": 0,
        }
        for c, k in (
            ("attach", "joint"),
            ("mode", "verified"),
            ("mode", "t1_fail"),
            ("mode", "iou_ppm"),
            ("mode", "f1_ppm"),
        )
    ]
    assert grade.decision(rows) == {"execution": 1, "geometry": 1}
    for i, key, v in (
        (0, "rise", 4),
        (0, "leave_min", 0),
        (0, "lo_ppm", 0),
        (1, "lo_ppm", 0),
        (2, "delta_ppm", 1),
        (3, "delta_ppm", -2001),
        (4, "delta_ppm", -2001),
    ):
        x = [r.copy() for r in rows]
        x[i][key] = v
        assert grade.decision(x) == {"execution": int(i != 0), "geometry": 0}
