import numpy as np

from experiments.structure.intrinsic_seam_spacing import fit, spacing


def test_coordinate_change():
    x = np.array([[0.0, 0.0], [1.0, 2.0], [3.0, 4.0]])
    y = x @ np.array([[0.0, 1.0], [-1.0, 0.0]]) + np.array([51.0, 7.0])
    assert np.linalg.norm(fit(x, y)[2]) < 1e-10
    assert np.linalg.norm(fit(x, x * [-1.0, 1.0])[2]) > 0.1


def test_single_edge():
    x = np.array([[0.0, 0.0], [1.0, 2.0]])
    assert np.allclose(fit(x, -x)[2], 0.0)
    assert spacing(x, x, [0])["same"] == 0


def test_distance_obstruction():
    x = np.array([[0.0, 0.0], [2.0, 0.0], [5.0, 0.0], [7.0, 0.0]])
    y = x.copy()
    y[2:, 0] += 50.0
    r = spacing(x, y, [0, 1])
    assert r["different"] == r["mid_different"] == 50.0
    assert not r["edge"] and not r["same"]
    assert spacing(x, y, [0, 0])["same"] == 50.0
