import math

from action_lookup import predict, train, vote
from anonymous_pattern import CLOSE, END, FREE, NEXT, OPEN

T = [OPEN, FREE, FREE, NEXT, CLOSE, FREE, FREE, END]


def test_swap_and_directed_ratio():
    tables = train([(T, [(3, math.log(1.25))])])
    _, _, rules, n, h = predict([OPEN + 2] + T[1:], tables)
    assert (n, h) == (1, 1)
    assert all(x == [["gather", 1, 1.25]] for x in rules.values())
    assert predict([OPEN + 1] + T[1:], tables)[2]["local"] == [0]


def test_rotation_and_missing():
    tables = train([(T, [(4, math.log(1.3))])])
    _, _, rules, n, h = predict([FREE, OPEN, FREE] + T[3:], tables)
    assert (n, h) == (0, 1)
    assert rules["exact"] == [0]
    assert rules["local"] == rules["backoff"] == [["gather", 1, 1.3]]
    assert vote([(0, 0), (1, 0.5)]) == (0, 0)
    assert vote([(2, 0.1), (2, 0.3), (1, 0.6)]) == (2, 0.2)


def test_close_order():
    seq = [OPEN, OPEN, FREE, NEXT, CLOSE, CLOSE, FREE, END]
    tables = train([(seq, [(1, 0.1), (3, math.log(1.5))])])
    _, stitches, rules, _, _ = predict(seq, tables)
    for (a, _, _), c in zip(stitches, rules["backoff"], strict=True):
        assert c == (["gather", 0, 1.5] if a[1] else 0)
