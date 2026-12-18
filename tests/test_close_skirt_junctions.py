from types import SimpleNamespace

import numpy as np
import pytest
from close_skirt_junctions import Closure


def test_delayed_projection():
    cs = SimpleNamespace(
        node=np.array([0, 0, 0, 3, 4, 4]),
        mass=np.array([2.0, 1.0, 1.0, 1.0, 1.0, 1.0]),
        inv_mass=np.ones(6),
    )
    a = Closure(np.array([3]), 2400)
    x = np.arange(18, dtype=float).reshape(6, 3)
    a.initialize(cs, x)
    for _ in range(600):
        np.testing.assert_array_equal(a.accept(x.copy()), x)
    y = a.accept(x.copy())
    assert np.allclose(y[:3], np.average(x[:3], axis=0, weights=cs.mass[:3]))
    np.testing.assert_array_equal(y[3:], x[3:])
    assert a.peak > 0
    with pytest.raises(ValueError):
        Closure(np.array([2]), 2400).initialize(cs, x)
    cs.inv_mass[0] = 0.0
    with pytest.raises(ValueError):
        a.initialize(cs, x)
