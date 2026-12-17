from types import SimpleNamespace

import numpy as np
from pool_quadrant_plans import costs


def test_arithmetic_and_geometric_disagree_under_one_extreme_model():
    s = SimpleNamespace(groups=np.array([0, 0, 1, 1]), offsets=np.array([0, 2, 4]))
    z = np.array([[4.0, 0.0, 2.0, 4.0], [4.0, 0.0, 2.0, 4.0], [-30.0, 0.0, 2.0, 4.0]])
    t = costs(s, z)
    assert t["mixture"][0] == t["product"][1] == 0
    assert t["mixture"][1] > 0 and t["product"][0] > 0
    for k, a in costs(s, z + np.array([[1000, 1000, -400, -400]])).items():
        assert np.allclose(t[k], a)
        assert np.allclose(a[2:], [2.0, 0.0])
