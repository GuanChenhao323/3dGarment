from draw_chord_reach import route


def test_priority_and_caps_are_separate():
    old = {"usable": True, "accepted": False}
    accepted = {"accepted": True}
    cone = {"accepted": True, "peak": 10.0002}
    r = route(old, accepted, cone)
    assert r == {
        "local10": "base",
        "cone10": "base",
        "local20": "second",
        "cone20": "second",
    }
    assert route(old, None, cone)["cone20"] == "cone"
    cone["peak"] = 9
    assert route(old, accepted, cone)["cone10"] == "cone"
    assert set(route({**old, "accepted": True}, accepted, cone).values()) == {"base"}
    assert set(route({**old, "usable": False}, accepted, cone).values()) == {"base"}


def test_minimum_evidence_for_adoption():
    from grade_chord_reach import gate

    def case(tag, b, v):
        return {
            "support": tag,
            "arm": "E",
            "stage": b,
            "verified": v,
            "joint": 1,
            "t1_fail": 0,
            "iou_ppm": 1,
            "f1_ppm": 1,
        }

    scores = [
        case(t, b, 1 + int(b == "cone10"))
        for t in ("all", "nonmodal", "novel")
        for b in ("local10", "cone10")
    ]
    contrast = [
        {
            "arm": "E",
            "control": "E",
            "stage": "cone10",
            "baseline": "local10",
            "metric": "verified",
            "lo_ppm": 1,
            "group_lo": 1,
        }
    ]
    assert gate(scores, contrast)[0]["pass"]
    scores[3]["verified"] = 1
    assert not gate(scores, contrast)[0]["pass"]
    scores[3]["verified"] = 2
    contrast[0]["group_lo"] = 0
    assert not gate(scores, contrast)[0]["pass"]
