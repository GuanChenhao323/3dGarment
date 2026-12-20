from continuous_contacts import annotated, collapse, compare, dimensions, variant


def make(pairs, ops=None, n=5):
    return annotated(
        ({"a": n, "b": n}, [(("a", i), ("b", j), f) for i, j, f in pairs]),
        ops=ops or [0] * len(pairs),
    )


def count(x, k="structural"):
    return dimensions(collapse(x, k))[1]


def test_orientation_and_wrap():
    assert count(make([(4, 2, 1), (0, 1, 1)])) == 1
    assert count(make([(4, 2, 1), (0, 3, 1)])) == 2
    assert count(make([(4, 2, 0), (0, 3, 0)])) == 1
    assert count(make([(4, 2, 0), (0, 3, 1)])) == 2
    assert count(make([(4, 2, 0), (1, 3, 0)])) == 2
    assert count(make([(i, (-i) % 5, 1) for i in range(5)])) == 1


def test_own_panel_stays_separate():
    data = annotated(
        ({"a": 4}, [(("a", 0), ("a", 3), 1), (("a", 1), ("a", 2), 1)]), ops=[0, 0]
    )
    assert count(data) == 2


def test_distinct_operations_and_values():
    pairs = [(0, 0, 0), (1, 1, 0)]
    for alt in (0, ["ease", 0, 0.1], ["gather", 1, 1.5]):
        x = make(pairs, [["gather", 0, 1.5], alt])
        assert count(x) == 1 and count(x, "directed") == 2
    x = make(pairs, [["gather", 0, 1.5], ["gather", 0, 1.6]])
    assert count(x, "directed") == 1 and count(x, "numerical") == 2
    y = make([(0, 0, 0)], [["gather", 0, 1.3]], 4)
    t = compare(variant(x), variant(y))
    assert t["directed"]["strict_donor"] == 1
    assert t["numerical"]["ordered"] == 0
