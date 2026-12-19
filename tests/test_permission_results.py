import pytest
from report_permission_vote import changes


def r(v):
    return {"kind": v, "side": v, "three": v}


def test_bundle_upper_bound():
    a = list(map(r, [0, 1, 1, 0, 0]))
    b = list(map(r, [1, 0, 0, 1, 1]))
    z = changes(a, b, [[0, 1], [2], [3, 4]])
    assert z["three_gain"] == 3 and z["three_loss"] == 2
    assert z["three_positive"] == 2 and z["three_negative"] == 1
    assert z["three_better"] == z["three_worse"] == 1


def test_different_stitch():
    with pytest.raises(ValueError):
        changes([r(0)], [r(1)], [])
    with pytest.raises(ValueError):
        changes([r(0)], [r(1)], [[0], [0]])
