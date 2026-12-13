import pytest
from bound_topology_ratio import coverage, stats


def test_shared_endpoint_closed():
    assert coverage([(1, 2), (2, 3), (2, 2), (4, 5)]) == 3
    assert coverage([(1, 2), (3, 4), (5, 6)]) == 1
    with pytest.raises(ValueError):
        coverage([(3, 1)])


def test_misses_count_seams_and_exclude_invalid_reference():
    g = {
        "a": [{"rank": j, "lo": j, "hi": j + 1, "consistent": j != 2} for j in range(3)]
    }
    assert stats(g, False)["min_misses"] == 1
    assert stats(g, False)["designs"] == 3
    assert stats(g, True)["min_misses"] == 0
