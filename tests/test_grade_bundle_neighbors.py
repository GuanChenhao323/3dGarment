from grade_bundle_neighbors import decision, local


def test_direction_before_quantity():
    a, b = ("a", 0), ("b", 0)
    truth = {(a, b): ("gather", a, 1.2, 300.0)}
    m = {a: a, b: b}
    assert local(m, truth, [["gather", b, a, 1.2]]) == [True, False, False]
    assert local(m, truth, [["gather", a, b, 1.4]]) == [True, True, False]
    assert local(m, truth, [["gather", a, b, 1.21]]) == [True, True, True]


def test_official_precedence_and_ties():
    scores = {"joint": 95, "typed": 94, "fixed": 94, "shift": 95}
    assert decision(scores, 2)["next"] == "stop"
    assert decision(scores, 3)["next"] == "construct"
    scores["shift"] = 94
    assert decision(scores, 3)["next"] == "project"
