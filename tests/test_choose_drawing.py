from experiments.structure.choose_drawing import select


def option(bad, initial=0, motion=0, n=2):
    return {"bad": bad, "n": n, "initial": initial, "motion": motion}


def test_distinct_policies():
    g = {"equal": option(1), "procedure": option(0, 3), "risk": 0.1}
    p = {
        "equal": option(0),
        "procedure": option(1),
        "emitted": option(0, 1),
        "risk": 0.2,
    }
    assert select([g, p]) == {
        "geometry": 0,
        "program": 1,
        "equal": 1,
        "lookup": 0,
        "mixed": 1,
        "pose": 0,
        "mixed_pose": 0,
    }
    assert select([g, None])["mixed"] == 0
    assert select([None, p])["mixed"] == 1
    assert select([None, None])["mixed"] == 0


def test_rate_and_ties():
    g = {"equal": option(1), "procedure": option(1), "risk": 0}
    p = {"equal": option(1, n=3), "procedure": option(1), "emitted": None, "risk": 0}
    c = select([g, p])
    assert c["equal"] == 1 and c["mixed"] == c["lookup"] == c["pose"] == 0
