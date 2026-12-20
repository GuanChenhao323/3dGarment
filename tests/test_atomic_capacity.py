from math import log

from audit_ordered_instructions import annotated

from experiments.structure.atomic_capacity import Single


def test_reverse_operand_does_not_reverse_donor():
    data = ({"a": 3}, [(("a", 0), ("a", 2), 0)])
    q = annotated(data, truth={(("a", 0), ("a", 2)): ("gather", ("a", 0), 1.3, 200.0)})

    def check(t, rate, flag=2):
        return Single(
            {
                "slots": [["a", 0, 3]],
                "bank": [[["a", "a", 0, 2, flag], [[t, log(rate), 1]]]],
            }
        ).solve(q)["level"]

    assert check(6, 1.3) == 4
    assert check(6, 1.4) == 3
    assert check(5, 1.3) == 2
    assert check(0, 1.0) == 1
    assert check(6, 1.3, 3) == 0
    assert check(5, 1.3, 0) == 4


def test_no_bundle_needed_across_two_self_stitches():
    data = ({"a": 4}, [(("a", 0), ("a", 3), 0), (("a", 1), ("a", 2), 1)])
    q = annotated(data, ops=[0, 0])
    model = Single(
        {
            "slots": [["a", 0, 4]],
            "bank": [
                [["a", "a", 0, 3, 0], [[0, 0.0, 2]]],
                [["a", "a", 1, 2, 1], [[0, 0.0, 1]]],
            ],
        }
    )
    assert model.solve(q)["level"] == 4
    assert model.solve(({"a": 5}, q[1]))["reason"] == "size"
