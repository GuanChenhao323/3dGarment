import pytest

from experiments.structure import interface_split as m


@pytest.mark.parametrize("flip", [0, 1])
def test_wrapped(flip):
    d = -1 if flip else 1
    sizes = {"a": 5, "b": 4}
    joins = [(("a", i), ("b", (1 + j * d) % 4), flip) for j, i in enumerate((4, 0, 1))]
    s, t = m.contract((sizes, joins))
    assert s == {"a": 3, "b": 2} and len(t) == 1 and t[0][2] == flip
    inverse = [(b, a, f) for a, b, f in reversed(joins)]
    assert m.contour_key(s, t) == m.contour_key(*m.contract((sizes, inverse)))
    assert len(m.contract((sizes, [joins[0], joins[2]]))[1]) == 2


def test_breaks():
    s = {"a": 4, "b": 4}

    def check(j, f):
        return len(
            m.contract((s, [(("a", 0), ("b", 1), 0), (("a", 1), ("b", j), f)]))[1]
        )

    assert check(2, 0) == 1
    assert check(2, 1) == check(3, 0) == check(0, 0) == 2
    assert (
        len(m.contract((s, [(("a", 0), ("a", 3), 1), (("a", 1), ("a", 2), 1)]))[1]) == 2
    )
    with pytest.raises(ValueError):
        check(1, 0)


def test_loop_and_free_runs():
    s = {"a": 4, "b": 4}
    full = [(("a", i), ("b", 3 - i), 1) for i in range(4)]
    assert m.contract((s, full))[0] == {"a": 1, "b": 1}
    q = ({"c": 2, "d": 2}, [(("c", 0), ("d", 0), 1)])
    key = m.contour_key(*q, True), m.contour_key(*q)
    r = m.score((s, full[:2]), q, key)
    assert r["interfaces"] == 1 and r["fixed_free"] == 0 and r["stitches"] == 0


def test_no_cross_candidate_completion():
    a = dict.fromkeys(m.FIELDS, 0)
    r = m.envelope([{**a, "panels": 1}, {**a, "stitches": 1}], [4, 6], 6)
    assert r["both"] == 0 and r["panels"] == r["stitches"] == 1
    assert m.envelope([a, a], [4, 6], 5)["bracket"] == 1
