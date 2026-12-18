from project_ease_endpoint import numerical


def test_numerical_does_not_change_program():
    a, b = ["a", 1], ["b", 2]
    ops = [["ease", b, a, 0.043], ["seam_equal", a, b], ["gather", a, b, 2.1]]
    assert numerical(ops) == [["gather", b, a, 1.043], *ops[1:]]
    assert ops[0] == ["ease", b, a, 0.043]
    assert numerical([["ease", a, b, 0]]) == [["gather", a, b, 1.0]]
