from itertools import permutations

from anonymous_pattern import CLOSE, END, FREE, NEXT, OPEN, plan
from train_live_address import VARIANTS, change, order


def test_order():
    assert order([3, 3, 2, 1, 1, 1, 0], "rounds", None) == [0, 2, 3, 6, 1, 4, 5]
    assert order([3, 3, 2, 1, 1, 1, 0], "recent", 1) == [3, 4, 5, 0, 1, 2, 6]


def test_all_closures():
    for perm in permutations(range(5)):
        live = list(range(5))
        tokens = [OPEN, OPEN + 1, FREE, NEXT, OPEN + 2, OPEN + 3, OPEN, NEXT]
        for k in perm:
            tokens.append(CLOSE + live.index(k))
            live.remove(k)
        tokens.append(END)
        for m in VARIANTS:
            u = change(tokens, m)
            assert change(u, m, True) == tokens
            assert change(change(tokens, m, True), m) == tokens
            assert plan(change(u, m, True)) == plan(tokens)
