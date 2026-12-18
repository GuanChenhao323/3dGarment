import numpy as np
from read_gather_order import log_fit


def test_log_estimates_are_conditional_and_clipped():
    x = np.array([[-1.0], [1.0], [-1.0], [1.0]])
    y = [1.1, 2.2, 1.1, 2.2]
    v = log_fit(x, np.array([[-100.0], [100.0]]), y)
    assert np.allclose(v[:, 0], [1.1, 2.2])
    assert np.allclose(v[:, 2], np.sqrt(1.1 * 2.2))
    assert np.allclose(v[:, 0], v[:, 1])
    w = log_fit(x[:2], x[:2], y[:2])
    assert w[0, 0] < w[1, 0] and w[0, 1] > w[1, 1]
