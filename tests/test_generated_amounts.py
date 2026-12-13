import math

import pytest
from anonymous_pattern import CLOSE, END, FREE, NEXT, OPEN
from generated_amounts import exchange, fit, group, prior


def test_change_only_ratio():
    a, b = ["p000", 0], ["p001", 0]
    op = [["gather", a, b, 1.2]]
    new = [["gather", a, b, 1.6]]
    wrong = [["gather", b, a, 1.2]]
    assert group("a", op, 1) == group("a", new, 2)
    assert group("a", op, 1) != group("a", wrong, 2)
    assert group("a", op, 1) != group("b", op, 2)
    assert group("a", [], 1) != group("a", [], 2)
    assert exchange(op, new) == new
    assert op[0][-1] == 1.2
    with pytest.raises(ValueError):
        exchange(op, wrong)
    with pytest.raises(ValueError):
        exchange(op, [["seam_equal", a, b]])


def test_conditional_median_and_fallback():
    a, b = ["p000", 0], ["p001", 0]
    t = [OPEN, FREE, FREE, NEXT, CLOSE, FREE, FREE, END]
    flipped = [OPEN + 2, *t[1:]]
    table = fit(
        [(t, [(3, math.log(1.25))]), (flipped, [(3, math.log(2.0))]), (t, [(0, 0)])]
    )
    for left, right, r in [(a, b, 1.25), (b, a, 2.0)]:
        v, h = prior(flipped, [["gather", left, right, 1.1]], table)
        assert h == [1, 0, 0] and v[0][-1] == r
    op = [["gather", ["p000", 1], b, 1.1]]
    assert prior([FREE, OPEN, FREE, *t[3:]], op, table)[1] == [0, 1, 0]
    assert prior([FREE, OPEN + 1, FREE, *t[3:]], op, table)[1] == [0, 0, 1]
