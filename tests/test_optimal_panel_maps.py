"""Check universal and existential predicates by exhaustive enumeration on small graphs."""

from itertools import permutations

import numpy as np
from match_witness import EPS, total
from optimal_panel_maps import Family


def test_cost_and_certificates():
    rng = np.random.default_rng(522)
    for n in range(2, 7):
        keys = list(permutations(range(n)))
        for noise in (0, EPS / 3):
            for _ in range(4):
                c = rng.integers(0, 3, (n, n)) + noise * rng.random((n, n))
                d = rng.random((n, n))
                values = [total(c, enumerate(p)) for p in keys]
                eligible = [
                    p
                    for p, v in zip(keys, values, strict=True)
                    if v <= min(values) + EPS
                ]
                f = Family(c)
                p = f.secondary(d)
                assert p in eligible
                assert total(d, enumerate(p)) == min(
                    total(d, enumerate(v)) for v in eligible
                )
                for i in range(n):
                    assert {v[i] for v in eligible} == set(f.allowed[i])
                edges = [(0, 0), (n - 1, 0), (0, 1)]
                valid = rng.random((n, n)) > 0.35

                def bad(p, ok=valid, terms=edges):
                    return next(((i, j) for i, j in terms if not ok[p[i], p[j]]), ())

                yes = f.success(bad)
                no = f.counterexample(edges, bad)
                assert (yes is not None) == any(not bad(k) for k in eligible)
                assert (no is not None) == any(bad(k) for k in eligible)
                if yes:
                    assert yes in eligible and not bad(yes)
                if no:
                    assert no in eligible and bad(no)


def test_accumulated_tolerance():
    c = np.ones((4, 4))
    for k in (0, 2):
        c[k, k] = c[k + 1, k + 1] = 0
        c[k, k + 1] = c[k + 1, k] = 0.375 * EPS
    d = np.eye(4)
    f = Family(c)
    best = f.secondary(d)
    assert total(c, enumerate(best)) <= EPS
    assert total(d, enumerate(best)) == 2
