from experiments.structure.transition_vocabulary import per_map


def test_cannot_mix_entries_of_one_bundle():
    eq = ("seam_equal", False, None, None)
    g = ("gather", True, 1.25, 100)
    target = {i: (None, None, None, eq) for i in range(2)}
    mapping = {0: 0, 1: 1}
    choices = [[eq, g], [g, eq]]
    assert list(per_map(mapping, target, [([0, 1], choices, [0, 1])])) == [1, 1, 1]
    assert list(per_map(mapping, target, [([0, 1], choices + [[eq, eq]], [0, 1])])) == [
        1,
        1,
        4,
    ]


def test_weakest_requirement_and_three_mm():
    ref = ("gather", True, 1.25, 125)
    target = {0: (None, None, None, ref)}
    entries = [
        [("gather", False, 1.25, None)],
        [("gather", True, 1.29, None)],
        [("gather", True, 1.27, None)],
    ]
    assert list(per_map({0: 0}, target, [([0], entries, [0, 1])])) == [2, 3, 4]
