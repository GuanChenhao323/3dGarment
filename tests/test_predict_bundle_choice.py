import math

import numpy as np
from dictionary_support import Samples

from experiments.structure import predict_bundle_choice as model


def test_cross_class():
    a, b = math.log(1.10), math.log(1.12)
    table = Samples([[5], [b], 1], [(0, [b])])
    assert model.coverage([3], [a], table, np.array([[100.0]])) == 1
    assert model.coverage([3], [a], table, np.array([[300.0]])) == 0
    assert model.coverage([4], [a], table, np.array([[100.0]])) == 0


def test_simultaneous():
    a, b = math.log(1.25), math.log(1.45)
    med = (a + b) / 2
    table = Samples([[5, 6], [med, med], 2], [(0, [a, b]), (1, [b, a])])
    receivers = np.full((2, 2), 300.0)
    assert model.coverage([5, 6], [a, a], table, receivers) == 0
    assert model.coverage([5, 6], [a, b], table, receivers) == 1


def test_switching_roles_and_ties():
    entries = [[[0], [0.0], 10], [[5], [0.4], 20]]
    menu = [[0, [0.0], [10, 0]], [1, [0.4], [0, 1]], [1, [0.3], [0, 5]]]
    ix = model.select(entries, menu, np.log([0.4, 0.6]))
    assert ix == {"height": 1, "mode": 1, "prior": 0, "fixed": 2, "joint": 0}
    menu[1][-1] = [0, 5]
    assert model.select(entries, menu, np.log([0.1, 0.9]))["joint"] == 1


def test_cross_class_weight():
    entries = [[[3], [0.1], 10], [[5], [0.3], 10]]
    menu = [[0, [0.1], [10, 5]], [1, [0.3], [0, 6]]]
    ix = model.select(entries, menu, np.log([0.35, 0.65]))
    assert ix["joint"] == 0 and ix["fixed"] == 1
