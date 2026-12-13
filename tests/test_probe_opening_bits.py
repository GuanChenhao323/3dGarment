import pytest
from probe_opening_bits import canonical, check_codes, distinguish


def test_remap():
    t = [7, 6, 8, 3, 9, 9, 9, 2]
    codes = {0: ["gather", 1, 1.4], 1: 0, 2: ["ease", 0, 0.1]}
    assert canonical(t) == [5, 6, 6, 3, 9, 9, 9, 2]
    assert check_codes(t, codes) == {0: ["gather", 0, 1.4], 1: 0, 2: ["ease", 1, 0.1]}
    with pytest.raises(ValueError):
        check_codes(t, {**codes, 4: 0})


def test_first():
    r = distinguish([7, 5, 6], [5, 6, 5])
    assert r["order"] == r["first_order"] == 1
    assert r["flip"] == 2 and r["first_flip"] == 0
    assert distinguish([8], [5])["first_both"] == 1
    assert distinguish([4, 7], [5, 5])["first_order"] == 0
    assert distinguish([7, 6], [5, 8])["exact_without_order"] == 1
