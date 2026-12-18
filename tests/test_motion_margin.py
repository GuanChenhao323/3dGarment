"""Check asymmetric tolerances, numeric scaling and converted edge identity."""

import pytest
from motion_margin import parameters, violations
from shared_lengths import slopes


def test_asymmetric_ease():
    a, b = ("p", 0), ("r", 0)
    op = ["ease", a, b, 0.1]
    data = {
        "analytic": {a: 110.0, b: 100.0},
        "metric": {a: 110.0, b: 104.0},
        "mesh25": {a: 110.0, b: 96.0},
    }
    assert slopes(op) == pytest.approx((1 / 1.1, 1.0))
    assert violations(data, [op]) == {"analytic": set(), "dxf": set(), "mesh": {0}}
    assert list(parameters(data, op, "fixed")) == [(1.0, 1.0, 2.9)]
    assert list(parameters(data, op, "scaled")) == [
        (1.0, 1.0, 2.99),
        (1.0, 1.04, 2.98),
        (1.0, 0.96, 2.99),
    ]


def test_equal_conversion():
    a, b = ("p", 0), ("r", 0)
    values = {
        "analytic": {a: 103.0, b: 100.0},
        "metric": {a: 103.001, b: 100.0},
        "mesh25": {a: 103.0, b: 100.0},
    }
    assert violations(values, [["seam_equal", a, b]]) == {
        "analytic": set(),
        "dxf": {0},
        "mesh": set(),
    }
