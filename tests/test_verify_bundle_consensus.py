from verify_bundle_consensus import ARMS, gate


def test_joint_retention():
    x = {"verified": 2, "joint": 1, "t1_fail": 1, "iou_ppm": 1900000, "f1_ppm": 1600000}
    rec = {k: dict(x) for k in ARMS}
    assert gate(rec, 2)["retain"] == 0
    rec["program"].update(joint=2, iou_ppm=1896000)
    assert gate(rec, 2) == {"retain": 1, "aligned": 1, "grouped": 1}
    rec["single"].update(joint=2)
    assert gate(rec, 2)["grouped"] == 0
    rec["measured"].update(joint=2)
    assert gate(rec, 2)["aligned"] == 0
    for key, v in [("iou_ppm", 1895999), ("f1_ppm", 1595999), ("t1_fail", 2)]:
        assert not gate({**rec, "program": {**rec["program"], key: v}}, 2)["retain"]
