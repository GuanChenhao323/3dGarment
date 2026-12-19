import itertools

import numpy as np
from assignment_substitution import minimum, optimum


def brute(c, d, f):
    n = len(c)
    for k in range(n + 1):
        for subset in itertools.combinations(range(n), k):
            if not set(f).issubset(subset):
                continue
            a = c.copy()
            a[list(subset)] = d[list(subset)]
            if np.trace(a) <= optimum(a) + 1e-8:
                return k


def test_mixed_replacements_exact():
    rng = np.random.default_rng(833)
    for n in range(2, 8):
        for _ in range(5):
            a = rng.uniform(0.0, 10.0, (n, n))
            d = rng.uniform(0.0, 10.0, (n, n))
            d += d.T
            np.fill_diagonal(d, 0.0)
            for f in ([], [0]):
                assert len(minimum(a, d, f)) == brute(a, d, f)


def test_ties_and_long_cycle():
    z = np.zeros((4, 4))
    assert not minimum(z, z, [])
    x = np.full((4, 4), 20.0)
    x[np.arange(4), [1, 2, 3, 0]] = 0.0
    np.fill_diagonal(x, 1.0)
    d = np.full_like(x, 10.0)
    np.fill_diagonal(d, 0.0)
    assert len(minimum(x, d, [])) == 1
