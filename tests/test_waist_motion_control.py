from types import SimpleNamespace

import numpy as np
import pytest
from waist_motion_control import Support, opening, winding


def test_loop_and_winding():
    x = np.array([[-1.0, 2, 1], [1.0, 2, 1], [1.0, 2, -1], [-1.0, 2, -1]])
    assert abs(winding(x)) == 1 and not winding(x + np.array([3.0, 0, 0]))
    m = SimpleNamespace(
        x=np.vstack((x, x - 1)),
        rest_2d=np.vstack((x, x))[:, [0, 2]],
        stitch_refs=[],
        edge_vertices={0: [0, 1], 1: [2, 3], 2: [4, 5], 3: [6, 7]},
        all_seam_pairs=lambda: [(1, 2), (3, 0), (5, 6), (7, 4)],
    )
    ids, bridges, rest = opening(m)
    assert set(ids) == {0, 1, 2, 3} and len(bridges) == 2 and rest == 4
    m.all_seam_pairs = lambda: [(1, 2)]
    with pytest.raises(ValueError):
        opening(m)


def test_release_and_shared_height():
    a = Support(np.array([0, 2]), 600)
    x = np.array([[1.0, 1.0, 2.0], [2.0, 3.0, 4.0], [3.0, 1.2, 4.0]])
    a.initialize(SimpleNamespace(node=np.array([0, 1, 0])), x)
    for _ in range(600):
        v = x.copy()
        v[:, 1] = 0.0
        assert np.array_equal(a.accept(v)[:, [0, 2]], x[:, [0, 2]])
    assert np.allclose(v[:, 1], [1.1, 0, 1.1])
    assert not a.accept(np.zeros_like(v)).any()
