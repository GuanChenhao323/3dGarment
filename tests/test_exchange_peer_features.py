import numpy as np
from exchange_peer_features import evaluate, key


def test_exchange_unit():
    path = {"status": "ok", "actions": [0, 1, 2]}
    assert key(path, [["gather", 0, 1.4]]) == key(path, [["gather", 0, 2.0]])
    assert key(path, [["gather", 0, 1.4]]) != key(path, [["gather", 1, 1.4]])
    obs, avg, draws = evaluate(
        np.array([[[2, 3], [1, 4]], [[0, 7], [3, 2]]]), np.array([[0, 1], [1, 0]])
    )
    np.testing.assert_array_equal(obs, [5, 5])
    np.testing.assert_array_equal(avg, [3, 8])
    np.testing.assert_array_equal(draws, [[5, 5], [1, 11]])
