from experiments.structure.trace_draft_feedback import tables


def test_all_self_paths_and_failures():
    base = {
        "valid": 1,
        "complete": 1,
        "full_rule": 1,
        "verified": 1,
        "joint": 1,
        "t2": 1,
        "self_pass": 1,
        "t1_fail": 0,
        "iou_ppm": 1,
        "f1_ppm": 1,
    }
    rows = []
    for a, b in [
        (base, base),
        ({**base, "joint": 0, "self_pass": 0}, base),
        (
            {
                **base,
                "complete": 0,
                "full_rule": 0,
                "joint": 0,
                "verified": 0,
                "t1_fail": 1,
            },
            {**base, "joint": 0, "self_pass": 0},
        ),
        (base, {**base, "joint": 0, "self_pass": 0}),
    ]:
        trial = {
            "unchanged_map": 0,
            "scores": {"aa": {"final": a}, "ha": {"final": b}},
            "peak_um": 11000,
        }
        rows.append({"trials": {"graph": trial, "proxy": trial}})
    counts = {
        r["self_event"]: r
        for r in tables(rows)
        if r["reader"] == "graph" and not r["same_map"]
    }
    assert (
        counts["gain"]["joint_gain_preserved"]
        == counts["gain"]["incomplete"]
        == counts["gain"]["new_cut"]
        == 1
    )
    assert counts["gain"]["over10"] == 2
    assert counts["loss"]["joint_loss"] == counts["loss"]["own"] == 1
    assert counts["both"]["joint"] == 1
    assert not counts["neither"]["joint"]
