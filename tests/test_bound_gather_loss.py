from bound_gather_loss import deficit, evaluate_map


def test_capacity_requires_distinct_panels():
    assert deficit([3, 6], [1, 10]) == 2
    assert deficit([3, 6], [10]) is None
    assert deficit([3, 6], [7, 4, 1]) == 0


def test_matching_stages():
    a, b, c, d, e = [("x", i) for i in range(5)]
    truth = {(a, b), (c, d)}
    edges = {v: v for v in (a, b, c, d, e)}

    def result(pairs):
        return evaluate_map(truth, {"x"}, edges, pairs, [5])

    bad, z, _ = result({(a, c), (b, d)})
    assert set(bad.values()) == {"elsewhere"} and z["partners"] and not z["complete"]
    bad, z, _ = result({(a, e), (c, d)})
    assert bad[a, b] == "one_free" and z["positions"] and not z["partners"]
    bad, z, _ = result({(c, d)})
    assert bad[a, b] == "both_free" and z["count"] and not z["positions"]


def test_flip_and_involutions():
    from audit_gather_permutation import compare, swaps

    a, b = ("x", 0), ("y", 0)
    assert compare({(a, b): True}, {(a, b): False}, {a: b, b: a}) == (1, 0)
    assert compare({(a, b): True}, {(a, b): True}, {a: b}) == (0, 0)
    assert swaps({"a": "b", "b": "a", "c": "c"})
    assert not swaps({"a": "b", "b": "c", "c": "a"})
