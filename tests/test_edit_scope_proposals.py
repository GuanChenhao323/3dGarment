import math

from experiments.structure.edit_scope_proposals import candidates, probability, propose

A = (("p", 0), ("q", 1))
B = (("p", 1), ("s", 2))


def test_training_directions_and_denominators():
    items = [
        {
            "stitches": [(*A, 1), (*B, 0)],
            "relations": [["gather", 1, 1.4], ["gather", 0, 1.4]],
        },
        {"stitches": [(*A, 0), (*B, 1)], "relations": [0, ["gather", 0, 1.1]]},
        {"stitches": [(*B, 1)], "relations": [["gather", 0, 1.3]]},
    ]
    groups, n = candidates(items)
    assert n == (3, 5, 3)
    assert groups == {tuple(sorted([A[::-1], B])): (1, 2), (B,): (1, 3)}


def test_require_joint_label_on_shared_bundle():
    rows = {
        1: ([([5, 0], [], 3), ([0, 6], [], 7)], [0.6, 0.4]),
        2: ([([5], [], 1)], [1]),
    }
    assert probability({1: [(0, 0), (1, 1)]}, rows, False) == 0
    assert math.isclose(
        probability({1: [(0, 0)], 2: [(0, 0)]}, rows, True), math.sqrt(0.3)
    )


def test_unavailable_groups_and_hard_filter():
    e = {(A,): (4, 6), (B,): (1, 2), (A, B): (1, 3)}
    rows = {1: ([([5, 0], [], 3), ([0, 5], [], 7)], [0.1, 0.9])}
    z = propose(e, {A: (1, 0, 0), B: (1, 1, 0)}, rows, {B})
    assert z["choices"]["pairs"][0] == (A,) and z["choices"]["soft"][0] == (B,)
    assert z["hard_dictionary"] == [(B,)]
    assert propose(e, {A: (1, 0, 0)}, rows, set())["dictionary"] == [(A,)]
