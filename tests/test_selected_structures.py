from experiments.structure import selected_structures as m


def test_novelty_ignores_names_and_start_but_preserves_multiplicity():
    c = m.Catalog()
    a = ({"a": 4, "b": 3}, [(("a", 0), ("b", 1), 1), (("a", 1), ("b", 2), 0)])
    b = ({"d": 3, "c": 4}, [(("d", 1), ("c", 3), 0), (("c", 2), ("d", 0), 1)])
    assert c.index(a) == c.index(b) == (0, 0)
    assert c.index((a[0], [(p, q, 1) for p, q, _ in a[1]])) == (0, 1)
    assert c.index((a[0], a[1][:1])) == (1, 2)
    assert c.index((a[0], [(("a", 0), ("a", 1), 1)])) == (2, 3)
    assert c.limits() == (3, 4)


def test_distinguish_wrong_new_and_familiar():
    rows = [
        {"limits": [2], "scores": {"m": [x]}, "target": [y]}
        for x, y in [(2, 3), (2, 2), (1, 2), (1, 1), (2, 0)]
    ]
    assert m.summarize(rows, 0, "m") == {
        "training": 2,
        "distinct": 2,
        "new": 3,
        "unique_new": 1,
        "new_hit": 1,
        "old_for_new": 1,
        "wrong_new_for_new": 1,
        "old_hit": 1,
    }
