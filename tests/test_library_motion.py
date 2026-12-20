import numpy as np
from seam_reach import floor_error

from experiments.structure.library_motion import floor, relaxed


def test_cross_interval():
    a = np.array([[0.0, 12.0, 40.0], [2.0, 20.0, 50.0]])
    b = np.array([[9.0, 10.0], [20.0, 11.0]])
    for op in (["seam_equal"], ["ease", 0, 0, 0.1], ["gather", 0, 0, 1.5]):
        actual = floor(op, a[:, :, None], b[:, None, :])
        expected = [[floor_error(op, u, v) for v in b.T] for u in a.T]
        assert np.allclose(actual, expected)


def test_motion_can_remove_a_pair_obstruction():
    ops = [["seam_equal", ("b", 0), ("a", 0)]]
    z = {"a": np.array([[[10.0, 10.0]]]), "b": np.array([[[20.0, 20.0]]])}
    assert not relaxed(z, ops)["possible"]
    z["b"][0, 0, 0] = 13.0
    assert relaxed(z, ops)["possible"]
