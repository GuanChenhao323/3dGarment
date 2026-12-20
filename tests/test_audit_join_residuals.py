from experiments.structure.audit_join_residuals import best, order


def test_flip_and_operand_are_distinct():
    s = {"p": 3, "q": 4}
    a, b = ("p", 1), ("q", 2)
    t = s, [(a, b, 0)]
    assert order((s, [(a, b, 1)]), t) == [0, 1]
    assert order((s, [(b, a, 0)]), t) == [1, 1]
    label = ("ease", True, 0.2, 200.0)
    assert best([(1, 0.0, 2)], 0, label) == 3
    assert best([(1, 0.0, 2)], 1, label) == 2
    assert best([(0, 0.0, 2)], 0, label) == 1
