from profile_obstruction import intersect


def test_parallel_dominated_and_tied_lines():
    assert intersect((3, 1), [(2, 1)], 0) is None
    assert intersect((1, 3), [(1, 2)], 0) == [0, 0]
    assert intersect((1, 1), [(1, 1)]) == [0, None]
    assert intersect((2, 1), [(1, 2)], 0) == [1, None]


def test_alternatives_can_exclude_different_weights():
    assert intersect((1, 2), [(0, 3), (3, 1)], 0) == [1, 2]
    assert intersect((2, 2), [(0, 3), (3, 1)]) is None
    assert intersect((2, 2), [(0, 3), (4, 1)], 0) == [2, 2]
