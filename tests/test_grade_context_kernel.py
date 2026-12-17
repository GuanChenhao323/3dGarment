from grade_context_kernel import ARMS, contrast, decide


def test_predeclared_routes():
    v = dict.fromkeys(ARMS, 94)
    assert decide(v) == "retain"
    assert decide({**v, "joint": 95}) == "joint"
    assert decide({**v, "joint": 95, "frequency": 95}) == "frequency"
    assert decide({**v, "plan": 96}) == "plan"
    assert decide({**v, "image": 96}) == "image"
    assert decide({**v, "shift": 96}) == "retain"


def test_contrast_counts():
    r = contrast([1, 1, 0, 1], [0, 1, 1, 0])
    assert (r["delta_ppm"], r["gain"], r["loss"]) == (250000, 2, 1)
    assert r["low_ppm"] < 0 < r["high_ppm"]
