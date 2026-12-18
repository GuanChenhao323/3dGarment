import pytest
from raw_request_support import level, options, rotate

A = ("a", 1)
B = ("b", 0)
KEY = (A, B)


def test_first_missing_property():
    def test(ops):
        return level(ops, ("gather", B, 1.3, 200), B)

    assert test([["ease", B, A, 0.2]]) == 0
    assert test([["gather", A, B, 1.3]]) == 1
    assert test([["gather", B, A, 1.1]]) == 2
    assert test([["gather", B, A, 1.31]]) == 3
    assert level([["seam_equal", A, B]], ("seam_equal", A, None, 200), B) == 3


def test_rotated_lengths():
    base = [["seam_equal", A, B], ["gather", B, A, 1.1]]
    x = options(KEY, (100, 130), base, (105, 100))
    assert x[3][-1] == ["gather", B, A, 1.3]
    assert x[4][-1] == ["gather", B, A, 1.3]
    assert x[6] == x[5] and x[7][-1] == ["ease", A, B, 0.05]
    assert x[7][-2] == base[-1]
    assert options(KEY, (100, 130), base, None)[6:] == [base, base]
    assert base[-1][-1] == 1.1


def test_rotation_excludes_self():
    x = (1, KEY, (10, 20))
    y = (7, KEY, (11, 21))
    assert rotate({0: [x]}) == {}
    assert rotate({0: [x, y]}) == {(1, KEY): (7, (11, 21)), (7, KEY): (1, (10, 20))}
    with pytest.raises(ValueError):
        rotate({0: [x, x]})
