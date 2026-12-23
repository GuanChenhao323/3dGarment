import numpy as np

from experiments.structure import predict_pose_prior as model


def test_clamp():
    a = np.array([[15.0, -5], [-15, 5]])
    b = model.shrink(a, -a)
    assert np.allclose(b.sum(axis=0), 0) and np.abs(b).sum(axis=1).max() == 3
    assert np.allclose(model.shrink(a, a * 0.99), -a * 0.005)


def test_ties():
    assert list(model.nearest(np.array([3, 3, 1, 3, 3, 3, 2, 2]))) == [0, 1, 2, 6, 7]


def test_pose_features():
    v, x = model.features({"verts": [[0, 0], [10, 8]], "place": [20, 30, 5, 0, 180, 0]})
    assert np.allclose(x, [1.5, 3.4, 0.5, 0, 0, -10])
    assert np.allclose(v.mean(0), 0)
