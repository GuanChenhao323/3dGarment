import pytest
from cover_quadrant_plans import allowed, classify


def test_preserve_chosen_option_outside_first_two():
    assert allowed([0, 4, 5], [[1, 0], [0]], [3, 0]) == {0, 1, 3, 4}
    with pytest.raises(ValueError):
        allowed([0, 4], [[1, 1]], [2])


def test_missing_witness_is_not_infeasibility():
    assert classify(False, "unknown")["excluded"] == 0
    assert classify(False, "feasible")["missed"] == 1
    with pytest.raises(ValueError):
        classify(True, "infeasible")
