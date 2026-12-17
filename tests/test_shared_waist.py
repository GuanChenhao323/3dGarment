import numpy as np
from shared_waist import Shared, consensus


def test_sewn_projection():
    keys = [8, 13, 8, 7, 8, 7]
    levels = np.array([1.0, 4.0, 2.0, 9.0, 6.0, 3.0])
    shared = consensus(keys, levels)
    np.testing.assert_array_equal(shared, [3.0, 4.0, 3.0, 6.0, 3.0, 6.0])
    assert shared.sum() == levels.sum()
    np.testing.assert_array_equal(consensus(keys, shared), shared)


def test_blend_and_persistence():
    g = Shared.__new__(Shared)
    g.start = g.ids = g.target = np.array([], int)
    g.waist = np.array([0, 1])
    g.level = np.array([1.0, 2.0])
    g.shared = np.array([1.5, 1.5])
    for t, expect in [(100, [1.25, 1.75]), (200, [1.5, 1.5]), (401, [1.5, 1.5])]:
        g.steps = t - 1
        np.testing.assert_allclose(g.accept(np.zeros((2, 3)))[:, 1], expect)
