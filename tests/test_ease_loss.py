import pytest
from audit_ease_loss import category, classify


def test_only_count_maps_where_erase_passes():
    a, b = ("a", 0), ("b", 0)
    x, y = ("x", 0), ("y", 0)
    ops = [["ease", a, b, 0.1]]
    blocks = [[[[{a: x, b: y}, {a: y, b: x}]]]]
    t = {(x, y): ("ease", x, 0.1, 100)}
    result = classify(blocks, ops, [True], {a: 100, b: 110}, {a: 130, b: 100}, t)
    assert result["reverse"] == {"only": 1, "necessary": 1}
    assert result["matched"] == {"only": 0, "necessary": 0}
    with pytest.raises(ValueError):
        classify(blocks, ops, [True], {a: 100, b: 110}, {a: 105, b: 100}, t)


def test_necessary_need_not_be_the_only_failure():
    a, b, c, d = [("x", i) for i in range(4)]
    ops = [["ease", a, b, 0.1], ["seam_equal", c, d]]
    blocks = [[[[{a: a, b: b}]]], [[[{c: c, d: d}]]]]
    t = dict.fromkeys([(a, b), (c, d)], ("seam_equal", a, None, 100))
    t[c, d] = ("seam_equal", c, None, 100)
    old = dict.fromkeys([a, b, c, d], 100)
    g = classify(blocks, ops, [True, False], old, old | {a: 108, d: 108}, t)
    assert g["equality"] == g["unchanged_other"] == {"only": 0, "necessary": 1}
    assert category(ops[0], True, "ease", {"side": 1, "three": 0}) == "bound"
    assert category(ops[0], False, "ease", {}) == "unchanged_ease"
    with pytest.raises(ValueError):
        category(ops[1], True, "ease", {})
