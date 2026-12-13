import itertools

import numpy as np
import pytest
from permute_peer_features import retained, weights


def test_matched_automorphisms():
    a = weights(
        {"slots": [2, 3, 6, 9], "pairs": [[0, 2], [1, 3]], "scores": [0.93, 0.97]}
    )
    assert retained(a, [1, 0, 3, 2]) and not np.array_equal(
        a, a[[1, 0, 3, 2]][:, [1, 0, 3, 2]]
    )
    assert sum(retained(a, list(v)) for v in itertools.permutations(range(4))) == 8
    with pytest.raises(ValueError):
        retained(a, [0, 0, 1, 2])
