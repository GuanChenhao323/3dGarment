import numpy as np
import pytest
from draw_supported_ease import limit, select, supported


def test_supported_fraction_solves_moving_denominator():
    t = limit(105, 110, 100, [0, 0.05, 0.1, 0.2])
    assert t[0] == 0 and t[-1] == t[-2] == 1
    assert 105 + 5 * t[1] == pytest.approx(1.05 * (105 - 5 * t[1]))
    assert 0 < t[1] < 1


def test_lower_coverage_includes_exact_tie():
    assert supported([0, 0.7, 1], [0.1, 0.1, 0.8]) == 0.7
    assert supported([0, 0.7, 1], [0.11, 0.09, 0.8]) == 0
    with pytest.raises(ValueError):
        supported([0, 1], [0.5, 0.3])


def test_uniform_preserves_per_design_allocated_excess_and_other_targets():
    entries = {
        "early": {
            "goal": [[110.0, 100.0], [100.0, 120.0], [110.0, 100.0]],
            "rules": [["ease", 0, 0.1], ["ease", 1, 0.2], ["gather", 0, 1.1]],
        },
        "no_ease": {"goal": [[105.0, 105.0], [110.0, 110.0], [110.0, 100.0]]},
    }
    bank = [[[[1], [0.1], 1]], [[[2], [0.2], 1], [[1], [0.2], 1]]]
    z = np.array([0, 0, 0])
    lookup = {(0, 0, 0): [0.1], (1, 0, 0): [0.2]}
    goals, info, budget = select(
        entries, z, bank, [0, 1, 3], [(0, 0), (1, 0), (0, 0)], lookup
    )
    assert budget == 10 and info["0"]["supported"] == 1 and info["1"]["supported"] == 0
    assert info["1"]["uniform"] == pytest.approx(1 / 3)
    assert all(v[2].tolist() == [110.0, 100.0] for v in goals.values())
