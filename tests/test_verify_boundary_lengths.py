import numpy as np
import pytest
from verify_boundary_lengths import compare, segments


def test_close_last_edge_and_record_threshold_change():
    p = np.array([[0, 0], [3, 0], [3, 1], [3, 4]])
    assert segments(p, [0, 1, 3]) == [3, 4, 5]
    with pytest.raises(ValueError):
        segments(p, [0, 1, 1])
    a, b = ("a", 0), ("b", 1)
    stats = compare(
        {a: 103.0, b: 100.0}, {a: 103.0 + 1e-9, b: 100.0}, [["seam_equal", a, b]], set()
    )
    assert stats["threshold_changes"] == stats["harmed"] == 1
    with pytest.raises(AssertionError):
        compare({a: 1.0}, {a: 2.0}, [], set())
