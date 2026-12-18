import pytest
from exchange_chord_rules import contribution, substitute


def test_direction_and_amount_swaps():
    a = ["a", 1]
    b = ["b", 2]
    x = ["gather", a, b, 1.1]
    y = ["gather", b, a, 1.6]
    assert substitute(x, y, "T") == x
    assert substitute(x, y, "D") == ["gather", b, a, 1.1]
    assert substitute(x, y, "V") == ["gather", a, b, 1.6]
    assert substitute(x, y, "TD+nonmodal") == y
    assert substitute(x, y, "TD+ease") == substitute(x, y, "D")
    assert substitute(x, y, "TDV") == y
    z = ["ease", a, b, 0.3]
    assert substitute(z, y, "DV") == z
    assert substitute(z, y, "T") == y
    with pytest.raises(ValueError):
        substitute(x, ["seam_equal", a, ["b", 3]], "TDV")


def test_interaction_attribution():
    v = {
        k: int("T" in k and "D" in k)
        for k in ("base", "T", "D", "V", "TD", "TV", "DV", "TDV")
    }
    assert contribution(v) == {"T": 3, "D": 3, "V": 0}
    v["TDV"] = 0
    c = contribution(v)
    assert c["V"] < 0 and sum(c.values()) == 0
