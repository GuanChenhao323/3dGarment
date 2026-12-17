from types import SimpleNamespace

import numpy as np
import pytest
from route_inseams import Route, hems, threaded, wind


def fixture():
    v = np.array([[10.0, 410, -30], [190, 410, -30], [10, 410, 30], [190, 410, 30]])
    x = np.vstack([v, v * [-1, 1, 1]])
    return SimpleNamespace(
        x=x,
        stitch_refs=[],
        seam_pairs=[np.array([[i, i + 2]]) for i in (0, 1, 4, 5)],
        edge_vertices={j: np.arange(j, j + 2) for j in range(0, 8, 2)},
    )


def test_bridges_and_axes():
    m = fixture()
    for sign, (ids, k) in hems(m).items():
        v = m.x[ids]
        assert threaded(v, k, sign) == (True, 60.0)
        assert threaded(v, k, -sign) == (False, 60.0)
        v[:, 1] = 80
        assert not threaded(v, k, sign)[0]
        v[:, 2] = 0
        assert wind(v, sign) is None


def test_release():
    m = fixture()
    r = Route(m)
    x = r.initialize(None, m.x * 0.001)
    initial = x.copy()
    for _ in range(200):
        r.accept(x)
    np.testing.assert_allclose(x[[0, 2, 4, 6], 0], [0.008, 0.008, -0.008, -0.008])
    np.testing.assert_array_equal(x[:, 1:], initial[:, 1:])
    for _ in range(200):
        r.accept(x)
    x[:, 0] = 0
    assert (r.accept(x)[:, 0] == 0).all()


def test_reject_missing_seam():
    m = fixture()
    m.seam_pairs.pop(0)
    with pytest.raises(ValueError):
        Route(m)
    with pytest.raises(ValueError):
        hems(m)
