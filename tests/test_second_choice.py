import itertools

import numpy as np
from propose_bundle_graphs import Search
from second_choice import select


def fixture():
    keys = [("a",), ("b",), ("a", "b")]
    masks = [(), (1, 0, 0), (0, 1, 0)]
    s = Search(keys, [masks, masks, [(), ((0, 0, 0),), ((1, 1, 1),)]])
    choices = {"emitted": [1, 4, 7], "top_one": [0, 3, 6], "top_two": [2, 5, 8]}
    return s, choices


def test_different_peak():
    s, c = fixture()
    v = select(s, c, np.array([0.0, 4.0, 2.0, 8.0, 0.0, 2.0, 9.0, 0.0, 2.0]))
    assert v["sum"].tolist() == [1, 4, 7]
    assert v["bottleneck"].tolist() == [2, 5, 8]


def test_exact_lexicographic_optimum():
    s, c = fixture()
    rng = np.random.default_rng(17)
    valid = []
    for item in itertools.product(range(3), range(3, 6), range(6, 9)):
        a = s.A @ np.isin(s.ind, item).astype(float)
        if np.all(a >= s.lo) and np.all(a <= s.hi):
            valid.append(list(item))
    assert len(valid) == 2
    for _ in range(16):
        cost = rng.integers(0, 8, size=9).astype(float)
        ids = select(s, c, cost)

        def evaluate(v, values=cost):
            return max(values[v]), sum(values[v])

        assert evaluate(ids["bottleneck"]) == min(map(evaluate, valid))
        assert evaluate(ids["sum"])[1] == min(x[1] for x in map(evaluate, valid))
        assert ids["restricted"].tolist() == [1, 4, 7]
        if evaluate(ids["sum"])[0] == evaluate(ids["bottleneck"])[0]:
            assert np.array_equal(ids["sum"], ids["bottleneck"])
