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
