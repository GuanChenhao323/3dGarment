from itertools import product

import numpy as np

from experiments.structure import band_degree_profiles as p
from experiments.structure import grade_band_degree_profiles as g


def test_top_four_against_complete_combinations():
    rng = np.random.default_rng(1428)
    labels = rng.integers(-1, 5, (13, 6))
    z = rng.integers(-4, 5, (4, 6, 6)).astype(float)
    z[0] = 0.0
    for assignment in (np.array([0, 1, 2, 2, 0, 1]), np.array([1, 1, 0, 0, 0, 0])):
        bank = p.blocks(labels, assignment)
        data = p.prepare(bank, z)
        inputs = []
        for vals in product(*(v for _, v in bank)):
            v = np.full(6, -1)
            for (ids, _), x in zip(bank, vals, strict=True):
                v[ids] = x
            if p.state(np.maximum(v, 0).sum()) == 2:
                inputs.append(v.tolist())
        for i, row in enumerate(z):
            exhaustive = sorted(
                inputs, key=lambda x: (-sum(row[j, d + 1] for j, d in enumerate(x)), x)
            )
            assert p.one(data, i, 6) == exhaustive[:4]


def test_membership_under_permutation():
    labels = np.array([[-1, 0, 2, 4], [3, 1, 3, -1]])
    membership = g.support(p.blocks(labels, np.array([0, 0, 1, 1])))
    assert membership([3, 1, 2, 4], (1, 2, 3, 4)) == (1, 1)
    assert membership([1, 2, 3, 4], (1, 2, 3, 4)) == (0, 1)
    assert membership([-1, -1, 2, 4], (2, 4)) == (0, 0)
    assert membership(None, (0, 2, 4)) == (0, 1)
    assert membership(None, (0, 2, 2)) == (0, 0)


def test_random_halves_nested():
    bands = np.arange(75) % 4
    r = p.regions(bands)
    assert np.array_equal(r["permuted"], r["random4"] // 2)
    assert np.array_equal(
        r["permuted"], np.random.default_rng(1428).permutation(bands >= 2)
    )
