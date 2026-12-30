import numpy as np
import pytest

from experiments.structure.linked_scores import Linked


def test_sparse_equivalent_and_global_coupling():
    a = np.array([[0, 2, 4], [1, 3, 4], [1, 3, 4], [0, 2, 4]])
    z = Linked(a, np.array([0, 0, 1, 1, 2]))
    w = z.mix(np.eye(4))
    np.testing.assert_allclose(
        w.T @ w,
        [
            [1, -1, 1, -1, 0],
            [-1, 1, -1, 1, 0],
            [1, -1, 1, -1, 0],
            [-1, 1, -1, 1, 0],
            [0, 0, 0, 0, 0],
        ],
    )
    with pytest.raises(ValueError):
        Linked(a[:, ::-1], np.array([0, 0, 1, 1, 2]))


def test_permuted_blocks_keep_each_complete_vector():
    g = np.repeat(np.arange(9), 2)
    a = 2 * np.arange(9) + np.arange(6)[:, None] % 2
    m = Linked(a, g)
    r = m.sample(25)
    for k, v in r.items():
        np.testing.assert_array_equal(m.sample(25)[k], v)
    assert not np.any(r["ranked"])
    assert not np.array_equal(r["linked"], r["permuted"])
    for j in range(9):
        left, right = [
            sorted(map(tuple, r[k][:, g == j])) for k in ("linked", "permuted")
        ]
        assert left == right
