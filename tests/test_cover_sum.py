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


def test_cycle_with_two_active_connections_per_panel():
    # A three-cycle with at least one coverable edge on each panel.
    keys = [("a",), ("b",), ("c",), ("a", "b"), ("a", "c"), ("b", "c")]
    masks = [(), (1, 0, 0), (0, 1, 0), (1, 1, 0), (1, 1, 0, 0)]
    vocab = [
        masks,
        masks,
        masks,
        [(), ((0, 0, 0),), ((0, 0, 1),)],
        [(), ((1, 0, 0),)],
        [(), ((1, 1, 0),)],
    ]
    search = Search(keys, vocab)
    t = compile_cover(search, {"c", "a", "b"})
    poss = []
    for x in product(*(range(len(k)) for k in vocab)):
        if not all(x[:3]):
            continue
        y = search.offsets[:-1] + np.array(x)
        bits = np.isin(search.ind, y).astype(float)
        lhs = search.A @ bits
        if (lhs >= search.lo).all() and (lhs <= search.hi).all():
            poss.append(bits)
    X = np.stack(poss)
    assert len(X) == 26
    z = np.random.default_rng(41).normal(size=X.shape[1])
    logz, p = t.posterior(z)
    assert np.isclose(logz, np.logaddexp.reduce(X @ z))
    assert np.allclose(p, np.exp(X @ z - logz) @ X)
    # Arbitrary constants per categorical variable do not change probabilities.
    offsets = np.arange(len(keys)) * 10.0
    zz, pp = t.posterior(z + offsets[search.groups])
    assert np.isclose(zz, logz + offsets.sum()) and np.allclose(pp, p)
    for k in np.flatnonzero(p > 0):
        x = z.copy()
        x[k] += 1e-6
        assert abs((t.posterior(x)[0] - logz) / 1e-6 - p[k]) < 1e-6
