from itertools import product

import numpy as np

from experiments.structure import receiver_joint_choice as p


def test_joint_against_exhaustive():
    rng = np.random.default_rng(68)
    for n in (1, 4, 8, 32):
        for _ in range(6):
            hits = [rng.random((k, n)) > 0.48 for k in (2, 3, 4, 2)]
            counts = [a.sum(1) + rng.integers(0, 10, size=len(a)) for a in hits]
            w = np.arange(n, 0, -1)

            def score(ids, hits=hits, w=w, counts=counts):
                x = np.array([h[j] for h, j in zip(hits, ids, strict=True)])
                return (
                    x.all(0) @ w,
                    x.sum(0) @ w,
                    sum(t[j] for t, j in zip(counts, ids, strict=True)),
                    tuple(-j for j in ids),
                )

            menu = list(product(*(range(len(h)) for h in hits)))
            a, b, u, v = p.optimize(hits, counts)
            assert tuple(a) == max(menu, key=lambda x: score(x)[1:])
            assert tuple(b) == max(menu, key=score)
            assert (u, v) == (score(a)[0], score(b)[0])


def test_empty_common_uses_global():
    tables = {
        k: (np.array([k]), np.array([[False], [True]]), np.array([0, 1]))
        for k in (0, 1)
    }
    sel, n, ids, delta = p.select(tables, tables, None)
    assert not n and not ids and not delta
    assert all(s == [1, 1] for s in sel.values())
