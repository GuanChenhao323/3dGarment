from itertools import permutations

import numpy as np

from experiments.structure.vector_location_scale import (
    bottleneck,
    disk,
    residual,
    separate,
)


def test_minimum_worst():
    rng = np.random.default_rng(19)
    for n in range(1, 7):
        for _ in range(5):
            matrix = rng.integers(0, 9, size=(n, n)).astype(float)
            matrix[matrix == 8] = np.inf
            assert bottleneck(matrix) == min(
                max(matrix[i, j] for i, j in enumerate(p))
                for p in permutations(range(n))
            )


def test_scale_intersection():
    x = np.array([[1.0, 0.0], [0.0, 2.0]])
    assert disk(x, x * 2, 0) == 2.0
    assert disk(x, x[::-1], 0.1) is None
    assert disk(x, -x, 0.1) is None
    assert disk(np.zeros_like(x), x, 2.0) == 0.0
    assert disk(x, np.array([[1.0, 0.0], [0.0, 5.0]]), 1.0) == 2.0


def test_midpoint_and_chord():
    x = np.array([[[-2.0, 0.0], [2.0, 0.0]]])
    assert separate(x, x + [0.0, 4.0])["mid"] == 1.0
    z = separate(x, x * 2)
    assert z["mid"] == 0.0 and z["scale"] == 2.0 and z["removed"] == 1.0


def test_directed_residuals():
    assert residual(90.0, 100.0, "ease", 0.3) == 10
    assert residual(120.0, 100.0, "ease", 0.3) == 0
    assert residual(150.0, 100.0, "gather", 1.5) == 0
