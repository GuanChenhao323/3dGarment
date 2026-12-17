from cone_fields import assess, correct, select


def test_side_and_amount_are_independent_and_can_conflict():
    a, b = ("a", 0), ("b", 0)
    op = ["ease", b, a, 0.05]
    ref = ["ease", a, b, 0.10]
    x = [(op, ref, 0.10, 100)]
    lengths = {a: 110, b: 100}
    assert assess(x, lengths, 2) == (0, 0, 0)
    assert assess(x, lengths, 4) == (0, 0, 0)
    assert assess(x, lengths, 6) == (1, 1, 1)
    assert correct(op, ref, 1) == op
    assert correct(op, ["seam_equal", a, b], 1)[0] == "seam_equal"
    assert correct(op, ["gather", a, b, 1.2], 7) == op
    assert correct(op, ["gather", a, b, 1.2], 8)[0] == "gather"


def test_decision_uses_minimum_number_of_fields_then_gain():
    arms = [
        {"verified": 11, "joint": n, "mask": i}
        for i, n in enumerate([4, 7, 8, 11, 9, 10, 11, 11, 9])
    ]
    assert select(arms) == 4
