from anonymous_pattern import CLOSE, FREE, OPEN
from predict_panel_boundaries import END, NEXT, choose, encode, second


def test_budgets():
    pool = [(0, 0, 0, j) for j in range(8)] + [(1,) * i for i in range(5, 12)]
    for k in range(len(pool) + 1):
        a, b = choose(pool[:k]).values()
        assert len(a) == len(b) == min(k, 8)
        assert len(set(map(len, b))) == len(set(map(len, pool[:k])))
        assert set(b) <= set(pool[:k])


def test_end():
    t = (FREE, OPEN, FREE, NEXT, CLOSE, FREE, FREE, END)
    assert second(t) and not second(t[:-1])
    assert second(t[:-1] + (NEXT,))
    assert encode(t)[4].tolist() == [CLOSE, 1, 0, 1]
