from local_draft_guidance import ballots, canonical, index, support


def test_fine_and_coarse():
    k = ("a", "b")
    a = {k: [(0, 3, 2)], ("a",): [1, 0], ("b",): [0, 0, 0, 1]}
    b = {k: [(0, 3, 0)], ("a",): [1, 0, 0]}
    assert ballots(a, b) == {k: ((0, 3, 0),)}
    assert ballots(a, b, True) == {k: (1,), ("a",): (1,)}
    b[k] = [(0, 3, 1)]
    assert ballots(a, b) == {}
    assert ballots(a, {}) == {}
    assert canonical(k, [(0, 1, 2), (3, 4, 1)]) == ((0, 1, 0), (3, 4, 1))


def test_no_duplicate_vote():
    from types import SimpleNamespace

    Tiny = SimpleNamespace(
        keys=[("a",), ("a", "a")],
        vocab=[[[], [1, 1]], [[], [[0, 1, 0]], [[0, 1, 2]], [[0, 1, 1]]]],
        offsets=[0, 2, 6],
    )

    a = {("a", "a"): [(0, 1, 0)], ("unknown",): [1]}
    assert support(ballots(a, a), index(Tiny, False)) == ([3, 4], 1)
    assert support(ballots(a, a, True), index(Tiny, True)) == ([3, 4, 5], 1)
