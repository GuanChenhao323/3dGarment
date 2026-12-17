import pytest
from gather_factors import effects, policies


def test_missed_spurious_reversed():
    p = [0, ["gather", 1, 1.8], ["gather", 0, 1.2]]
    q = [["gather", 1, 1.3], 0, ["gather", 1, 1.45]]
    r = policies(p, q)
    assert r["predicted"] == p and r["sda"] == q
    assert r["s"] == [["gather", 1, 1.1], 0, p[2]]
    assert r["d"] == [0, p[1], ["gather", 1, 1.2]]
    assert r["a"] == [0, p[1], ["gather", 0, 1.45]]
    assert r["sa"] == [q[0], 0, r["a"][2]]
    assert r["da"] == [0, p[1], q[2]]
    assert r["sd"] == [r["s"][0], 0, r["d"][2]]


def test_interaction_credit_is_split_and_harm_is_signed():
    # Two exclusions disappear only after site and amount are both fixed.
    # Correcting direction always adds one.
    assert effects([2, 2, 3, 3, 2, 0, 3, 1]) == [6, -6, 6]
    assert effects([1] * 7 + [0]) == [2, 2, 2]
    with pytest.raises(ValueError):
        effects([1] * 7)


def test_non_gather_cannot_be_relabelled():
    with pytest.raises(ValueError):
        policies([0], [["ease", 0, 0.02]])
    with pytest.raises(ValueError):
        policies([0, 0], [0])
