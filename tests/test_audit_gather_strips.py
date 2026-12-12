import numpy as np
import pytest
from audit_gather_strips import classify, outcome, possible, strip
from scipy.optimize import linprog


def test_receiver_side_ratio_also_changes_tolerance():
    a, b = ("a", 0), ("b", 0)
    op = ["gather", a, b, 2.0]
    assert strip(op, a) == ("forward", (0.5, 3.0))
    assert strip(op, b) == ("reverse", (2.0, 6.0))
    assert possible((25.0, 25.0), (56.0, 56.0), strip(op, b)[1])
    assert not possible((25.0, 25.0), (56.01, 56.01), strip(op, b)[1])


def test_separate_bounds_and_conflict():
    ref = (0.5, 3.0)
    plain = (1.0, 3.0)
    assert classify((30, 50), (10, 60), ref, plain) == "conflict"
    assert classify((30, 50), (10, 20), ref, plain) == "prediction"
    assert classify((30, 50), (30, 50), ref, plain) == "geometry"
    assert classify((12, 50), (0, 60), ref, plain) == "overlap"
    with pytest.raises(ValueError):
        outcome(True, False, False, False, "conflict")


def test_strip_intersection_matches_linear_program():
    rng = np.random.default_rng(1213)
    for _ in range(100):
        a, b = np.sort(rng.uniform(1, 170, (2, 2)), axis=1)
        bands = [(rng.uniform(0.35, 2.0), rng.uniform(3, 7)) for _ in range(2)]
        matrix = [[z * s, -z] for s, _ in bands for z in (1, -1)]
        rhs = [w for _, w in bands for _ in (1, -1)]
        assert (
            possible(a, b, *bands)
            == linprog([0, 0], matrix, rhs, bounds=[a, b], method="highs").success
        )
