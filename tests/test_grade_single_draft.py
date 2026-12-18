from grade_single_draft import ARMS, FAIL, gate, transitions


def test_exploratory_gate():
    b = dict.fromkeys(FAIL, 0) | {
        "verified": 115,
        "joint": 60,
        "iou_ppm": 370000000,
        "f1_ppm": 385000000,
    }
    a = {**b, "verified": 116, "iou_ppm": 369000000}
    assert gate(a, b, b, 500)["advance"]
    assert not gate(a, b, a, 500)["advance"]
    for k, v in (
        ("joint", 59),
        ("drawing_failed", 1),
        ("iou_ppm", 368999999),
        ("verified", 115),
    ):
        assert not gate({**a, k: v}, b, b, 500)["advance"]


def test_incidence_transitions():
    def item(v, changed):
        return {
            "incidence": v,
            "complete": v,
            "verified": v,
            "joint": 0,
            "changed": changed,
        }

    rows = [{"scores": {k: item(int(k != "joint"), int(k != "joint")) for k in ARMS}}]
    x = transitions(rows)
    assert len(x) == 12
    assert all(
        z["verified_gain"]
        == z["complete_gain"]
        == z["n"]
        == int((z["before"], z["after"]) == (0, 1))
        for z in x
    )
