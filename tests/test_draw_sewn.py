from experiments.structure.draw_sewn import passes, read_draft


def test_invalid_stays_in_arm():
    assert read_draft("", {"invalid": "bad"}, "geometry", None) == {
        "reader": None,
        "projection": {"use": "rejected"},
    }


def test_geometry_replacement_requires_both_endpoints():
    delta = {
        "joint": 1,
        "verified": 1,
        "t1_fail": 0,
        "iou_ppm": -500000,
        "f1_ppm": -500000,
    }
    assert passes(delta, 500)
    for k, value in delta.items():
        assert not passes({**delta, k: value + (1 if k == "t1_fail" else -1)}, 500)
