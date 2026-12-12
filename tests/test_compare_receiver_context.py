import numpy as np
import pytest
from compare_receiver_context import cluster


def test_bootstrap_resamples_whole_designs():
    values = np.array([[1, 1, 1, 100, 100], [-3, -3, -3, -900, -900]])
    counts = np.array([1, 3])
    v = cluster(values, counts)
    assert v[0].tolist() == [-500000, -1000000, 1000000]
    assert v[-1].tolist() == [-200, -300, 100]
    assert np.array_equal(v, cluster(values, counts))
    with pytest.raises(ValueError):
        cluster(values, np.array([0, 3]))
