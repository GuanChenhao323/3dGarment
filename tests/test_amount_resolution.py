import itertools

import numpy as np
from amount_resolution import catalog, nearest


def test_empirical_nested_catalogs_for_both_sides():
    for c, kind, side in (
        (1, "ease", 0),
        (2, "ease", 1),
        (5, "gather", 0),
        (6, "gather", 1),
    ):
        a = catalog(c, np.linspace(0.11, 0.3, 100))
        assert list(map(len, a)) == [1, 3, 7, 15, 31, 101]
        for x, y in itertools.pairwise(a):
            assert all(v in y for v in x)
            assert all(v[:2] == [kind, side] for v in y)
            assert nearest(y, x[0][2]) == x[0]


def test_absent_numeric_field_and_constant_amounts():
    assert catalog(0, [0, 0]) == [[0]] * 6
    assert nearest([0], None) == 0
    assert all(len(a) == 1 for a in catalog(3, [np.log(1.1)] * 10))
