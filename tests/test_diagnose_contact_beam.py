from diagnose_contact_beam import level


def test_only_incident_panels_needed():
    x = {"a": 4, "b": 4}
    s = [(("a", 0), ("b", 0), 0), (("a", 1), ("b", 1), 1)]
    assert level((x, s), (x, s)) == 4
    assert level((x, s), ({**x, "c": 3}, s)) == 2
    assert level((x, s), (x, s[:1])) == 0
    assert level((x, s), (x, [s[0], (("a", 1), ("a", 2), 1)])) == 1
    assert level((x, s), (x, [s[0], (("a", 1), ("b", 2), 1)])) == 2
    assert level((x, s), (x, [s[0], (("a", 1), ("b", 1), 0)])) == 3


def test_weights_and_renaming():
    sizes = dict.fromkeys("abc", 7)

    def path(a, b, c, n):
        return [((a, i), (b, i), 0) for i in range(n)] + [
            ((b, i), (c, i), 0) for i in range(n, 4)
        ]

    assert level((sizes, path("a", "b", "c", 1)), (sizes, path("c", "a", "b", 1))) == 4
    assert level((sizes, path("a", "b", "c", 1)), (sizes, path("a", "b", "c", 2))) == 1
