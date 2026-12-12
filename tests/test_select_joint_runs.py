import numpy as np
from select_joint_runs import MODES, choose, unit


def test_shift_and_order():
    d = {"a": [0.1, 0.3], "b": [0.2, 0.1]}
    r = choose([5, 0, 2, 1], ["a", "b", "a", "z"], {"a": 1, "b": 1}, d, d, d)
    assert r["prior"] == 5 and r["nearest"] == 0 and r["shifted"] == 5
    assert r["latent"] == 0 and r["shift_centroid"] == 5
    assert choose([4], ["z"], {}, d, d, d) == dict.fromkeys(MODES, 4)


def test_norm():
    assert np.allclose(
        unit(np.array([[0.0, 0.0], [3.0, 4.0]])), [[0.0, 0.0], [0.6, 0.8]]
    )
