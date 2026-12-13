import pytest
from anonymous_pattern import CLOSE, END, FREE, NEXT, OPEN
from rank_order_replays import METHODS, choose, combine, orders
from score_anonymous_beam import shape
from train_contact_order import arrange


def test_preserve_directed_pairs_and_no_contact():
    t = [OPEN + 3, FREE, FREE, NEXT, FREE, CLOSE, FREE, END]
    a, b = orders(t)
    assert a == t and b != t
    g = shape(b)
    assert arrange(g, list(reversed(g[0]))) == t
    isolated = [OPEN + 1, CLOSE, FREE, END]
    assert orders(isolated) == [isolated]


def test_mixture_and_shift():
    r = {"logp": -4, "actions": [1, 2]}
    z = combine(r, ([-2, -3], [[-1, -4], [-2, -4]]))
    assert z["mixed"] == -1.75 and z["lift"] == 1.75
    assert choose([z, z]) == dict.fromkeys(METHODS, 0)
    assert choose([]) == dict.fromkeys(METHODS)
    with pytest.raises(ValueError):
        combine(r, ([-3, -3], [[-1, -4]]))
