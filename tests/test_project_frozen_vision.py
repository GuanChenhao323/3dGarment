import numpy as np
import pytest
from project_frozen_vision import matrix, transform


def test_train_only_affine_and_unchanged_width():
    x = np.arange(35, dtype=np.float32).reshape(5, 7)
    mu = x[:3].mean(0)
    sd = x[:3].std(0, ddof=1)
    a = matrix(7, 3)
    y = transform(x, mu, sd, a)
    assert np.array_equal(a, matrix(7, 3))
    assert y.shape == (5, 3) and y.dtype == np.float32
    assert np.allclose(y[:3], transform(x[:3], mu, sd, a))
    assert np.allclose(y[1], 0)
    with pytest.raises(ValueError):
        transform(x, mu, sd * 0, a)
