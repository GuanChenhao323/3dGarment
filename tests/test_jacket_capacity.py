from jacket_span_capacity import deficit, minimum


def test_gap_budget_is_per_panel_and_invariant_to_cyclic_origin():
    s = {"a": 10, "b": 5, "c": 6}
    edges = [
        (("a", i), ("b" if i < 5 else "c", j), 1)
        for i, j in ((1, 0), (3, 2), (5, 1), (7, 4))
    ]
    req = minimum((s, edges))
    assert req == [4, 4, 8]
    assert deficit([6, 6, 6], req) == 2
    assert deficit([7, 6, 6], req) == 1
    assert deficit([8, 4, 4], req) == 0
    assert deficit([8, 3, 5], req) == 1
    assert minimum((s, [((k, (i + 3) % 10), b, f) for (k, i), b, f in edges])) == req
