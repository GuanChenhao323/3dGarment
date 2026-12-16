from itertools import product

import numpy as np
import pytest
from local_request_conflict import local_fit
from seam_scale_conflicts import corner, loss

A = ("u", 1)
B = ("v", 2)
KEY = (A, B)


def test_equal_against_double():
    ops = [["seam_equal", A, B], ["gather", A, B, 2.0]]
    assert corner(KEY, ops) == (12.0, 9.0)
    assert loss(KEY, ops, (120.0, 60.0)) == pytest.approx(0.9)
    assert loss(KEY, ops, (12.0, 6.0)) == 0.0
    assert corner(KEY, [ops[0], ["ease", B, A, 0.08]]) is None


def test_scale_certificate_against_independent_linear_program():
    variants = [["seam_equal", A, B]] + [
        [tag, a, b, r]
        for a, b in (KEY, KEY[::-1])
        for tag, r in (
            ("ease", 0.08),
            ("gather", 1.1),
            ("gather", 1.37),
            ("gather", 2.0),
        )
    ]
    for v, w in product(variants, repeat=2):
        ops = [v, w]
        for lengths in ((80.0, 100.0), (400.0, 120.0)):
            z = loss(KEY, ops, lengths)
            assert z == pytest.approx(loss(KEY[::-1], ops, lengths[::-1]))
            for limit in np.array([0.0, 0.1, 0.25, 0.5, 0.9]):
                bounds = [((1 - limit) * s, None) for s in lengths]
                assert local_fit(KEY, bounds, ops) == (z <= limit + 1e-9)
