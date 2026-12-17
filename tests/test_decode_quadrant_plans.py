from types import SimpleNamespace

import numpy as np
import pytest
from decode_quadrant_plans import evidence


def test_local_absence_and_ties():
    d = SimpleNamespace(offsets=np.array([0, 3, 4, 6]))
    s = np.array([2.0, 2.0, 3.0, -1.0, 0.0, -1.0])
    p = {"actions": [3], "picks": [0, 0, 0], "regret": 1.0, "mismatch": 0}
    assert evidence(d, s, p) == [[2, 0], [0], [0, 1]]
    with pytest.raises(ValueError):
        evidence(d, s, {**p, "regret": 0.0})
    with pytest.raises(ValueError):
        evidence(d, s, {**p, "mismatch": 1})
