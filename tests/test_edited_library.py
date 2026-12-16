import numpy as np
from bound_edited_library import costs, stack, support


def test_no_mixing_drawings_or_reusing_reference_join():
    d = np.full((2, 4, 4), 100.0)
    d[0, :2, 0] = 0.0
    d[1, 2, 2] = 0.0
    d[1, 3, 3] = 0.0
    assert support(d)["20"] == {"best": 2, "complete": 0, "any_hit": 1, "candidates": 2}


def test_orientation_and_scale_recovery():
    x = np.arange(32).reshape(4, 2, 2, 2) + 1.0
    width = np.full((4, 2, 2), 40.0)
    ref = (x, width, 200.0)
    altered = x[:, ::-1, ::-1, ::-1] * [-2.0, 2.0]
    d = costs(stack([ref, (altered, 2 * width, 800.0)]), ref)
    assert np.all(np.diag(d["native"][0]) == 0)
    assert np.all(np.diag(d["area"][1]) == 0)
    assert np.all(np.diag(d["box"][1]) == 0)
    assert np.all(np.diag(d["symmetric"][1]) > 0)
