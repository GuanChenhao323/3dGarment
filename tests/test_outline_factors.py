"""Factor swaps on synthetic centered panels."""

import numpy as np
import pytest

from experiments.structure.outline_factors import factors, swap


def test_box_exchanges():
    p = np.array([[-2.0, -2.0], [2.0, -2.0], [2.0, 2.0], [-2.0, 2.0]])
    q = np.array([[-3.0, -1.0], [3.0, -1.0], [0.0, 2.0]])
    free = p * [4, 2]
    assert swap(p, q, free, 3, "original") is p
    assert swap(p, q, free, 3, "size_aspect_shape") is q
    np.testing.assert_allclose(swap(p, q, free, 3, "common"), p * 3)
    np.testing.assert_allclose(swap(p, q, free, 3, "free"), free)
    a = factors(p)
    b = factors(q)
    for label in (
        "size",
        "aspect",
        "shape",
        "size_aspect",
        "aspect_shape",
        "size_shape",
    ):
        v = factors(swap(p, q, free, 3, label))
        for i, k in enumerate(("size", "aspect", "shape")):
            np.testing.assert_allclose(v[i], (b if k in label.split("_") else a)[i])
    with pytest.raises(ValueError):
        factors(p * [1, 0])
