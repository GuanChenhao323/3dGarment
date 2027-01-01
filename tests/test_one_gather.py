from experiments.structure.one_gather import choose, together


def test_support_and_disagreement():
    x = dict(enumerate(range(8)))
    assert together(x, x)
    assert not together(x, {**x, 1: 0})
    assert not together(x, dict(enumerate(range(7))))
    assert together(x, {**x, 9: 90})


def test_only_direct_recipients():
    x = dict(enumerate(range(16)))
    y = dict(enumerate(range(8)))
    z = {k: k for k in range(8, 16)}
    assert choose(
        {3: ("x", 0.2), 4: ("y", 0.9), 1: ("z", 0.9)}, {"x": x, "y": y, "z": z}
    ) == {"query": 3, "all": [1, 3, 4], "tied": [1, 3, 4]}
    assert not together(y, z)


def test_no_question_or_no_evidence():
    assert choose({}, {})["query"] is None
    a = choose({5: ("x", 0.1), 2: ("y", 0.1), 1: ("z", 0.01)}, {})
    assert a == {"query": 2, "tied": [2], "all": [1, 2, 5]}
