from audit_ordered_instructions import annotated, rings
from operation_distance import READERS, assigned, distances, replacement


def test_parallel_bundle_costs_one_and_cannot_mix_commands_within_it():
    data = ({"a": 2, "b": 2}, [(("a", i), ("b", i), i) for i in (0, 1)])
    goal = ["gather", 0, 1.5]
    target = rings(annotated(data, ops=[0, 0]), True)
    codes = {k: ([goal, 0] if k == "original" else [0, goal]) for k in READERS}
    v = distances(
        data,
        [(0, 0, 0), (0, 0, 1)],
        codes,
        target,
        {"bank": [[None]]},
        {(0, 0): [(0, 0, 1.0, 1.0)] * 2},
    )
    for k in (*READERS, "mix"):
        assert v[k]["full"]["full"] == 1
        assert v[k]["role"]["role"] == 1


def test_assignment_cannot_take_same_target_twice():
    rows = {(0, 0): (0, 1), (1, 0): (0, 2), (0, 1): (2, 3), (1, 1): (1, 4)}
    assert assigned(rows, 2) == (1, [1, 4])
    assert assigned({(0, 0): (1, 3), (1, 0): (0, 5)}, 2) is None


def test_shared_scalar_in_tolerance_intersection():
    opt = (5, ["gather", 0, 1.8], 1.11, 2.0)
    a = ("gather", True, 1.51, 300.0)
    b = ("gather", True, 1.53, 300.0)
    c = ("gather", True, 1.7, 300.0)
    fix = replacement([(opt, a), (opt, b)])
    assert fix[0] == fix[1] and 1.514 < fix[0][2] < 1.526
    assert replacement([(opt, a), (opt, c)]) is None
