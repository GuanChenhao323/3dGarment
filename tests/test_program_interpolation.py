import numpy as np

from experiments.structure.program_interpolation import check_one, mix


def test_joint_coefficients_and_no_self():
    a = np.zeros((3, 2, 5))
    a[:, :, 0] = a[:, :, 2] = np.array([[1.5, 1.25], [1.1, 1.1], [1.9, 1.9]])
    a[:, :, 1] = 1000
    r = check_one(a, [1, 2, 3], 0)
    assert r["whole"] == r["bundle_mix"] == 0 and r["scalar_mix"] == 1
    a[:, 1, 4] = 1
    r = check_one(a, [1, 2, 3], 0)
    assert r["bundle_mix"] == 1 and not r["whole_mix"]
    assert check_one(a, [1, 2, 3], 1)["gather_outside"] == 2


def test_fixed_and_reversed_ranges():
    x = np.array([[1.0, 2.0, 1.0], [3.0, 1.0, 1.0]])
    y = np.array([2.0, 1.5, 1.0])
    assert np.allclose(mix(x, y, np.full(3, 100), y), (0, 1, 0.5))
    assert mix(x, y + 0.2, np.full(3, 100), y) is None
