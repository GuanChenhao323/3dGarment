import itertools
import math

import pytest

from experiments.structure.predict_neural_gather_count import distribution, freeze


def test_direct_mode():
    p = [[0.35, 0.32, 0.33], [0.71, 0.16, 0.13], [0.49, 0.25, 0.26]]
    mass = [0.0] * 4
    for row in itertools.product(range(3), repeat=3):
        mass[sum(bool(z) for z in row)] += math.prod(
            v[i] for i, v in zip(row, p, strict=True)
        )
    assert distribution(p) == pytest.approx(mass)
    v = freeze(p, [[0, 0]] * 3, [0, 0, 0])
    assert v["ranking"] == [0, 2, 1]
    assert v["decisions"]["marginal"] == [["gather", 1, 1.1], 0, ["gather", 1, 1.1]]
    assert sum(bool(a) for a in v["decisions"]["mode"]) == mass.index(max(mass))


def test_ties():
    z = freeze([[0.5, 0.25, 0.25]], [[0, 0]], [0])
    assert z["decisions"]["mode"] == z["decisions"]["marginal"] == [0]
    assert z["decisions"]["expectation"] == [["gather", 0, 1.1]]
    assert freeze([], [], [])["law"] == [1.0]
