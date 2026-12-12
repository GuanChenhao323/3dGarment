from exchange_panels import choose


def test_closure():
    t = [
        ("a", "b", True, [8, 7, 0, 0]),
        ("a", "c", False, [1, 1, 4, 1]),
        ("c", "d", True, [3, 3, 4, 1]),
    ]
    assert choose(t, set()) == ({"a", "c", "d"}, {0}, set())
    assert choose(t, {"d"}) == (set(), {0}, {0})


def test_conflict_and_self():
    t = [
        ("a", "a", True, [4, 0, 0, 1]),
        ("b", "b", True, [5, 0, 0, 1]),
        ("a", "b", False, [1, 1, 1, 5]),
    ]
    assert choose(t, set()) == ({"a"}, {0, 1}, {1})
    assert choose([("p", "p", True, [4, 0, 0, 5])], set()) == (set(), {0}, {0})


def test_unresolved_may_not_worsen():
    t = [("a", "a", True, [4, 0, 0, 0]), ("a", "b", False, [8, 8, 10, 10])]
    assert choose(t, set()) == (set(), {0, 1}, {0, 1})
