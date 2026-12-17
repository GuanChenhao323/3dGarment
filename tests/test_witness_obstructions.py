"""Test assignment and directionality by hand and against exhaustive bijections."""

from itertools import permutations, product

import numpy as np
import pytest
from witness_obstructions import errors, minimum_counts


def test_components_cannot_reuse_the_target():
    block = [[[[0]], [[11]]], [[[0]], [[7]]]]
    assert minimum_counts([block], lambda c: c) == [7]
    with pytest.raises(ValueError, match="Invalid assignment"):
        minimum_counts([block[:1]], lambda c: c)


def test_do_not_mix_maps_for_a_joint_test():
    block = [[[[0, 1, 1], [1, 0, 1]]]]
    assert minimum_counts([block], lambda c: c) == [0, 0, 1]


def test_component_assignment_against_all_permutations_and_rotations():
    rng = np.random.default_rng(42)
    for n in range(1, 5):
        x = rng.integers(0, 6, size=(n, n, 2, 3))
        oracle = np.min(
            [
                sum(x[i, j, r[i]] for i, j in enumerate(p))
                for p in permutations(range(n))
                for r in product(range(2), repeat=n)
            ],
            axis=0,
        )
        assert minimum_counts([x, x], lambda c: c) == (2 * oracle).tolist()


def test_multiple_failures_on_one_seam_count_only_once():
    a, b = ("a", 0), ("b", 1)
    x, y = ("x", 1), ("y", 2)
    mapping = {a: x, b: y}
    truth = {(x, y): ("gather", y, 2.0, 100.0)}
    intervals = {a: (99.0, 101.0), b: (99.0, 101.0)}
    after = {a: 100.0, b: 100.0}
    assert errors(mapping, [["seam_equal", a, b]], truth, intervals, after) == [
        1,
        1,
        1,
        1,
        1,
        1,
        1,
    ]
    intervals[b] = (199.0, 201.0)
    after[b] = 200.0
    assert errors(mapping, [["gather", a, b, 2.0]], truth, intervals, after) == [
        0,
        1,
        1,
        0,
        0,
        1,
        1,
    ]
    assert errors(mapping, [["gather", b, a, 2.0]], truth, intervals, after) == [0] * 7
    with pytest.raises(ValueError, match="Incomplete component"):
        errors({b: y}, [["seam_equal", a, b]], truth, intervals, after)
