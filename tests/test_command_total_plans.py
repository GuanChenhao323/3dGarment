from collections import defaultdict
from itertools import product

import numpy as np

from experiments.structure.command_total_plans import menu, paths


def test_pool_types():
    x = menu([([0], [], 1), ([3], [], 1), ([6], [], 1)], np.log([0.45, 0.30, 0.25]))
    assert x[1][:2] == (1, 0) and x[1][3] == 1
    assert np.isclose(np.exp(x[1][2]), 0.55)
    assert paths([x])[0] == (1,)


def test_mass_and_best_are_different():
    data = [[(0, 0, np.log(0.6), 0), (1, 0, np.log(0.4), 1)]] * 2
    local, n, d = paths(data)
    assert local == (0, 0) and n == (1, 0)
    assert d[n][2] == (0, 1) and np.isclose(np.exp(d[n][0]), 0.48)


def test_bivariate_against_exhaustive():
    keys = [(0, 1), (1, 0), (0, 0), (1, 2)]
    rng = np.random.default_rng(1212)
    m = [
        [
            (g, e, w, j)
            for j, ((g, e), w) in enumerate(
                zip(keys, np.log(rng.dirichlet(np.ones(4))), strict=True)
            )
        ]
        for _ in range(4)
    ]
    _, _, d = paths(m)
    enum = defaultdict(list)
    for p in product(range(4), repeat=4):
        g, e, s = [sum(a[i][k] for a, i in zip(m, p, strict=True)) for k in range(3)]
        enum[g, e].append((s, p))
    assert d.keys() == enum.keys()
    for k, choices in enum.items():
        assert np.isclose(d[k][0], np.logaddexp.reduce([x for x, p in choices]))
        assert d[k][1:] == max(choices)
