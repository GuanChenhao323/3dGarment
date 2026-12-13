import numpy as np
import pytest
from amount_randomization import randomize


def test_fixed_and_exchange():
    z = np.array([[[4, 1], [2, 4]], [[0, 2], [6, 2]]])
    fixed = np.array([[[2, 0]]])
    observed, expected, p = randomize([z, fixed])
    assert observed.tolist() == [12, 3]
    assert expected.tolist() == [8, 4.5]
    assert p.tolist() == [1, 1]
    with pytest.raises(ValueError):
        randomize([z[:1]])


def test_preserve_source_vectors():
    z = np.tile(np.arange(7)[None, :, None], (7, 1, 2))
    z[:, :, 1] = np.eye(7, dtype=int)
    observed, expected, p = randomize([z])
    assert observed.tolist() == [21, 7]
    assert expected.tolist() == [21, 1]
    assert p[0] == 1 and p[1] < 0.005
