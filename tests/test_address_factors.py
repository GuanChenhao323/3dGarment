import numpy as np

from experiments.structure.address_factors import choices_for, factors


def test_only_the_requested_part_of_the_key_propagates():
    c = (5,)
    p, q = ((0, 1, 0),), ((1, 0, 0),)
    n, m = ("a", "b"), ("c", "d")
    keys = {(n, p): 1, (n, q): 2, (m, p): 3, (m, q): 4}
    full = {(c, i): (np.array([i]), {i: [(i,)]}) for i in keys.values()}
    full[c, None] = (np.arange(1, 5), {i: [(i,)] for i in keys.values()})
    books, _ = factors(full, keys)
    z = choices_for(books, c, n, p, 1, np.arange(5), {})
    assert [a[:, 0].tolist() for a in z] == [
        [4, 3, 2, 1],
        [2, 1, 4, 3],
        [3, 1, 4, 2],
        [1, 4, 3, 2],
    ]
