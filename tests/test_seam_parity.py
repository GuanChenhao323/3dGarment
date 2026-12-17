import numpy as np
import pytest
from audit_seam_parity import pairing_delta, signs


def test_cycle_parallel_edges_and_self_seams():
    assert signs([(1, 1, 0)]) == (True, 0)
    assert signs([(1, 1, 1)]) == (False, None)
    assert signs([(0, 1, 0), (0, 1, 1)]) == (False, None)
    assert signs([(0, 1, 1), (1, 2, 1), (2, 0, 1)]) == (False, None)
    assert signs([(0, 1, 1), (1, 2, 1), (2, 0, 0)]) == (True, 1)
    assert signs([(0, 1, 1), (2, 3, 1), (3, 4, 0)]) == (True, 2)


@pytest.mark.parametrize("n", [2, 3, 4, 5])
def test_reversal_keeps_middle_only_for_odd_counts(n):
    a = np.arange(n * 2).reshape(n, 2)
    b = a.copy()
    b[:, 1] = a[::-1, 1]
    assert pairing_delta(a, b, True) == {"nodes": n, "changed": n - n % 2, "ends": 2}
    assert pairing_delta(a, a, False)["changed"] == 0
    with pytest.raises(ValueError):
        pairing_delta(a, b, False)
