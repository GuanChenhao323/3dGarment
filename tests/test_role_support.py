"""Check physical donors, sparse backoff, fixed replacement counts, and paired tables."""

import pytest
from project_role_support import combine, decide, fit, lookup, masks, role


def test_dispute_mask_shift_is_left_within_disagreements():
    rows = [
        {"pos": pos, "support": s}
        for pos, s in zip((0, 2, 4, 5, 7), (0, 1, 0, 0, None), strict=True)
    ]
    assert masks(rows) == {"supported": [0, 4, 5], "shift": [0, 2, 5]}
    assert masks(rows[:1]) == {"supported": [0], "shift": [0]}
    assert masks([]) == {"supported": [], "shift": []}
    assert combine(range(8), range(8, 16), [0, 4, 5]) == [0, 9, 10, 11, 4, 5, 14, 15]
    with pytest.raises(ValueError):
        combine([1], [2], [1])


def test_canonical_donor_with_identical_words():
    a, b = ["a", 0], ["b", 0]
    g = {
        "panels": [{"name": x, "edges": [0]} for x in ("a", "b")],
        "stitches": [[b, a, 0]],
    }
    addr = next(fit.addresses(g))
    side, keys, _, tie = addr
    assert tie and side
    bank = [{}, {}, {keys[2]: [8, 0, 0, 0, 0]}]
    assert lookup(addr, bank) == (3, None, False)
    p = [["seam_equal", b, a]]
    e = [["gather", b, a, 1.3]]
    assert role(e[0]) == 4
    assert not masks(decide(g, p, e, bank))["supported"]
    bank[1][keys[1]] = [3, 0, 0, 0, 1]
    assert not masks(decide(g, p, e, bank))["supported"]
    bank[0][keys[0]] = [1, 0, 0, 1, 0]
    assert masks(decide(g, p, e, bank))["supported"] == [0]
    assert not decide(
        g, [["gather", b, a, 1.7]], e, [{keys[0]: [0, 0, 0, 0, 3]}, {}, {}]
    )


def test_anonymous_donor_flip():
    a, b = ["a", 0], ["b", 0]
    g = {
        "panels": [{"name": "a", "edges": [0, 1]}, {"name": "b", "edges": [0]}],
        "stitches": [[b, a, 0]],
    }
    side, keys, rev, tie = next(fit.addresses(g))
    assert rev and not tie and side
    p = [["ease", a, b, 0.1]]
    e = [["gather", b, a, 1.2]]
    assert decide(g, p, e, [{}, {}, {keys[2]: [0, 0, 5, 1, 0]}])[0]["support"] == 1
    assert decide(g, p, e, [{}, {}, {keys[2]: [0, 0, 5, 0, 1]}])[0]["support"] == 0
    with pytest.raises(ValueError, match="Donor drift"):
        decide(g, p, e, [{}, {}, {keys[2]: [0, 5, 0, 0, 0]}])
