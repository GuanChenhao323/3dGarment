from fractions import Fraction as F

import pytest
from bound_amount_hull import CODES, bound, evaluate_range

from sewable.gen.stitch_program import compact


def test_boundary_witness():
    req = ["gather", ["x", 0], F(3, 2), 90]
    assert evaluate_range([F(5, 4), F(7, 4)], req) == (False, True, "inside", "1/2")
    assert evaluate_range([F(29, 20)], req) == (True, True, "inside", "0")
    assert evaluate_range([F(29, 20) - F(1, 10**10)], req)[2] == "higher"
    assert evaluate_range([F(2)], req)[2] == "lower"
    assert evaluate_range([F(0)], ["ease", ["x", 0], F(1, 8), 27])[0]


def test_donor_and_mixture():
    a, b = ["x", 0], ["y", 1]
    req = {compact([a, b]): ["gather", a, 1.5, 100]}
    methods = {
        k: [["gather", a, b, v]]
        for k, v in zip(CODES, (1.2, 1.6, 1.2, 1.6), strict=True)
    }
    result, _ = bound(req, methods)
    assert result["EF"] == [0, 0]
    assert result[CODES] == [0, 1]
    methods["E"][0][1:3] = [b, a]
    with pytest.raises(ValueError):
        bound(req, methods)
