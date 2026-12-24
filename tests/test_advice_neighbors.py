from collections import Counter

from experiments.structure import advice_neighbors as m


def test_trigger_transitivity():
    assert m.partition([{1}, {3}, {1, 2}, {2}, set()], {0}) == [
        "trigger",
        "separate",
        "neighbor",
        "neighbor",
        "separate",
    ]


def test_harm_and_loss():
    a = {"fixed": 1, "broken": 0, "saved": 9}
    b = {"fixed": 0, "broken": 0, "saved": 4}
    c = {"fixed": 0, "broken": 1, "saved": -3}
    z = Counter(m.compare(a, b))
    z.update(m.compare(c, b))
    assert m.summarize(z) == {"repair": -1, "harm": -1, "saved": 2}
    assert z["worse"] == 5 and z["better"] == 7
