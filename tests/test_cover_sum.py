from itertools import product

import numpy as np
from propose_bundle_graphs import Search

from experiments.structure.cover_sum import compile_cover, count_values


def test_marginals_and_decisions_match_exhaustive_enumeration():
    keys = [
        ("a",),
        ("b",),
        ("c",),
        ("d",),
        ("a", "b"),
        ("a", "a"),
        ("c", "c"),
        ("c", "d"),
    ]
    vocab = [
        [(), (1, 0, 0, 0), (1, 1, 0), (1, 1, 1, 1), (1, 1, 0, 0)],
        [(), (1, 0, 0), (1, 1, 0)],
        [(), (1, 1, 0), (0, 0, 0)],
        [(), (1, 0, 0)],
        [(), ((0, 0, 0),), ((0, 0, 1),), ((0, 0, 0), (1, 1, 0))],
        [(), ((2, 3, 0),)],
        [(), ((0, 1, 0),)],
        [(), ((0, 0, 0),)],
    ]
    search = Search(keys, vocab)
    tape = compile_cover(search, {"a", "b", "c"})
    valid = []
    for opt in product(*(range(len(s)) for s in vocab)):
        if not all(opt[:3]) or opt[3]:
            continue
        ids = search.offsets[:-1] + np.array(opt)
        lhs = search.A @ np.isin(search.ind, ids).astype(float)
        if (lhs >= search.lo).all() and (lhs <= search.hi).all():
            valid.append(ids)
    assert len(valid) == 10
    for seed in range(4):
        z = np.random.default_rng(seed).normal(size=len(search.ind)) * seed
        scores = np.array([z[v].sum() for v in valid])
        logZ = np.logaddexp.reduce(scores)
        prob = sum(
            np.isin(search.ind, v) * p
            for v, p in zip(valid, np.exp(scores - logZ), strict=True)
        )
        total, actual = tape.posterior(z)
        assert np.isclose(total, logZ) and np.allclose(actual, prob)
        u = count_values(search, actual)
        assert np.isclose(
            u[search.offsets[4] + 1],
            prob[search.offsets[4] + 1 : search.offsets[4] + 3].sum(),
        )
        for w in (np.zeros_like(u), u):
            ids, t, s = tape.best(z, w)
            assert any(np.array_equal(ids, v) for v in valid)
            assert np.isclose(t, w[ids].sum()) and np.isclose(s, z[ids].sum())
            high = max(w[v].sum() for v in valid)
            assert np.isclose(t, high)
            assert np.isclose(
                s, max(z[v].sum() for v in valid if abs(w[v].sum() - high) < 1e-10)
            )
