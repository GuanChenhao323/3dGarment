from experiments.structure import grade_height_programs as m


def test_signed_misses_partition_without_assuming_geometric_alignment():
    for oriented in range(2):
        for level in range(4):
            r = {
                "complete": int(level > 0),
                "full_rule": int(level > 1),
                "joint": int(level > 2),
            }
            z = m.decompose(r, {"oriented": oriented})
            assert (
                sum(z[k] for k in ("unmapped", "wrong", "downstream", "ordered_joint"))
                == oriented
            )
            assert z["ordered_joint"] + z["off_order"] == r["joint"]


def test_promotion_requires_evidence_and_geometric_controls():
    t = {
        ("all", k, p): {
            "joint": 10,
            "verified": 12,
            "t1_fail": 3,
            "iou_sum": 20,
            "f1_sum": 30,
            "n": 500,
        }
        for k in m.pred.ARMS
        for p in m.POLICIES
    }
    a = t["all", "height", "predicted"]
    a["joint"] = 11
    pair = {"group": "all", "metric": "joint", "control": "mean", "lo": 0}
    assert m.decision(t, [pair])["promote"] == 0
    pair["lo"] = 1
    assert m.decision(t, [pair])["promote"] == 1
    t["all", "height", "mode"]["verified"] = 13
    assert m.decision(t, [pair])["promote"] == 0
