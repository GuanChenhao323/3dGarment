import math

import pytest

from experiments.structure.paired_positions import choose, information, select


def test_identical_and_independent():
    assert information([(0, 1), (1, 0)] * 10) == pytest.approx(math.log(2))
    assert information([(0, 0), (1, 1), (0, 1), (1, 0)]) == pytest.approx(0)
    table = {(0, 1): (0.3,), (1, 2): (0.5,), (0, 3): (0.2,), (0, 2): (0.5,)}
    assert list(select(table, [3, 2, 0, 1])) == [(0, 2)]
    assert list(select(table, [3, 2, 1])) == [(1, 2)]


def test_incompatible_marginal_pair_and_signed_weights():
    y = [(0, 1), (0, 2), (1, 0), (2, 0)]
    assert choose(y, [4, 3, 5, 1], (1, 2)) == ((1, 0), (0, 0), 1)
    assert choose(y, [1, 1, 1, 1], (2, 0))[0] == (2, 0)
    assert choose(y, [1, -2, 3, -1], (0, 0)) == ((1, 0), (1, 0), 0)
