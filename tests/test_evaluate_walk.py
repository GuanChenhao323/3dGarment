from experiments.structure.evaluate_walk import decision, quality


def test_limits_and_direction():
    assert quality(0, 0, 0) == 3
    assert quality(0, ["ease", 0, 0.1], 0) == 0
    e = ["ease", 1, 0.1]
    assert quality(e, ["ease", 0, 0.1], 110) == 1
    assert quality(e, ["ease", 1, 0.129], 110) == 3
    assert quality(e, ["ease", 1, 0.131], 110) == 2
    assert quality(["gather", 0, 1.5], ["gather", 0, 1.54], 150) == 2


def test_nested_decision():
    idx = {
        ("all", m): {"roles": 100, "full": 60}
        for m in ("gap", "named", "rooted", "ends")
    }
    idx["all", "gap"]["roles"] = 108
    idx["unseen", "gap"] = {"roles": 4}
    idx["unseen", "named"] = {"roles": 1}
    assert decision(idx) == 1
    idx["all", "named"]["full"] += 1
    assert decision(idx) == 0
