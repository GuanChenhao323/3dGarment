import numpy as np
import pytest
from plan_silent_caption import scores


def test_identical_null_and_negative_control():
    j = [1.0, 2.0, 3.0]
    s = [3.0, 2.0, 1.0]
    v = scores(j, s, s, s, False)
    for k in ("joint", "transfer", "placebo"):
        np.testing.assert_array_equal(v[k], j)
    with pytest.raises(ValueError):
        scores(j, s, j, s, False)
    with pytest.raises(ValueError):
        scores(j, s, s, [1], True)


def test_add_only_the_within_model_difference():
    j = np.array([9.0, 11.0, 7.0])
    c = np.array([2.0, 3.0, 1.0])
    v = scores(j, c + 1, c, c + 3, True)
    np.testing.assert_array_equal(v["transfer"], j - 1)
    np.testing.assert_array_equal(v["placebo"], j + 2)
    w = scores(j, c + 21, c + 20, c + 23, True)
    for k in ("transfer", "placebo"):
        np.testing.assert_array_equal(v[k], w[k])
