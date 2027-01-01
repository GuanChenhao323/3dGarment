import numpy as np
import pytest

from experiments.structure.program_peer_audit import verify


def test_clique_and_distinct_peer_limits():
    v = np.array([[1.5, 1.5], [1.5, 2], [2, 1.5]])
    a = np.zeros((3, 2, 5))
    a[:, :, 0] = a[:, :, 2] = v
    a[:, :, 1] = 100
    r = {
        "ids": [1, 2, 3],
        "n": 3,
        "point": [1.5, 1.5],
        "members": [1],
        "conflict": True,
        "neighbors": [2, 1, 1],
        "hits": 0,
        "expected": 0,
    }
    assert verify(a, r["ids"], r)["bundle"] == [0, 0, 0]
    a[:, 1, 4] = 1
    result = verify(a, r["ids"], r)
    assert result["bundle"] == result["scalar"] == [1, 0, 0]
    assert result["counts"] == [0, 0, 0]
    with pytest.raises(ValueError):
        verify(a, r["ids"], dict(r, members=[1, 2]))
