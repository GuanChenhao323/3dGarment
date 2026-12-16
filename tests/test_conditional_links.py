import itertools

import numpy as np
import pytest
from conditional_links import Conditional, Star


def test_against_cartesian_products():
    groups = [
        [(0, 0, 1), (1, 1, 1), (1, 2, 1), (9, 3, 1)],
        [(0, 4, 2), (6, 5, 2), (3, 6, 2)],
        [(0, 7, 1), (2, 8, 1), (8, 9, 1)],
    ]
    matches = {}
    for row in itertools.product(*groups):
        bits = 0
        for b, _, _ in row:
            if bits & b:
                break
            bits |= b
        else:
            matches.setdefault(bits, []).append(row)
    targets = list(matches) + [0, 1, 1]
    star = Star(targets, groups)
    for z in (
        np.zeros(10),
        np.linspace(-1000, 1000, 10),
        np.random.default_rng(1212).normal(size=10),
    ):
        brute = [
            np.logaddexp.reduce(
                [sum(z[pos] * w for _, pos, w in row) for row in matches[m]]
            )
            for m in targets
        ]
        assert star.log_z(z) == pytest.approx(brute)
    with pytest.raises(ValueError):
        Star([16], groups)


def test_identical_occupancy_and_unique_links():
    keys = [("a",), ("b",), ("a", "b"), ("a", "a")]
    vocab = [
        [(), (1, 0), (1, 0, 0), (1, 1)],
        [(), (1,)],
        [(), ((0, 0, 0),)],
        [(), ((0, 1, 2),)],
    ]
    z = np.array([0.0, 3.0, 5.0, 2.0, 0.0, -1.0, -2.0, 5.0, 3.0, -1.0])
    out = Conditional(keys, vocab).scores(z)
    assert np.array_equal(out["joint"], z)

    def total(k, ids):
        return sum(out[k][list(ids)])

    for ids in ((1, 5, 7, 8), (2, 5, 7, 8), (3, 4, 6, 9)):
        diff = total("conditional", ids) - total("conditional", (0, 4, 6, 8))
        assert diff == pytest.approx(z[ids[0]] + z[ids[1]])
    assert total("half", (1, 5, 7, 8)) == pytest.approx(3.0 - 1.0 + 4.0)
    assert np.array_equal(
        Conditional([("p",)], [[(), (0, 0, 0)]]).scores([1.0, 2.0])["conditional"],
        [1.0, 2.0],
    )


def test_malformed():
    with pytest.raises(ValueError):
        Conditional([("p",), ("p", "p")], [[(), (1, 0, 0)], [(), ((0, 0, 1),)]])
