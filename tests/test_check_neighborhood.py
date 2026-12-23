from experiments.structure.check_neighborhood import witness


def test_crossings():
    assert witness([9, 0], [0, 2], 1) == (None, "dominated")
    assert witness([4, 1, 0], [8, 4, 0], 1) == (None, "combined")
    assert witness([4, 2, 0], [8, 4, 0], 1) == ([[1, 2], [1, 2]], "possible")
    assert witness([2, 2], [0, 3], 1) == ([[0, 1], [0, 1]], "possible")
    assert witness([0, 4], [0, 4], 0) == ([[1, 1], [1, 1]], "possible")
