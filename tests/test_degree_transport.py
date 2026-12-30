import itertools
from pathlib import Path

import numpy as np
import pytest
from scipy.special import softmax


@pytest.fixture
def api(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    pytest.importorskip("torch")
    from propose_bundle_graphs import Search

    from experiments.structure import degree_transport as d

    return d, Search


def test_relative_scaling(api):
    t, _ = api
    a = np.array([[0.3, 0.7], [1e-75, 1.0]])
    b = np.array([[0.02, 0.97, 0.01], [0.25, 0.5, 0.25]])
    k = np.array(
        [[[1.0, 5.0, 3.0], [1.0, 3.0, 6.0]], [[4.0, 1.0, 0.001], [5.0, 2.0, 5.0]]]
    )
    z, _, err = t.balance(k, a, b)
    assert err < 1e-7
    joint = np.exp(z) * a[:, :, None] * b[:, None, :]
    np.testing.assert_allclose(joint.sum(1), b, rtol=1e-7, atol=0)
    np.testing.assert_allclose(joint.sum(2), a, rtol=1e-7, atol=0)

    def interaction(x):
        return x[:, :1, :1] + x[:, 1:, 1:] - x[:, 1:, :1] - x[:, :1, 1:]

    np.testing.assert_allclose(interaction(z), interaction(np.log(k)), atol=1e-10)
    unit, _, _ = t.balance(a[:, :, None] * b[:, None, :], a, b)
    assert np.max(np.abs(unit)) < 1e-10
    with pytest.raises(ValueError):
        t.balance(-k, a, b)


def test_independent_stopping(api):
    d, _ = api
    k = np.array([[[1.0, 1.0], [1.0, 1.0]], [[1.0, 0.0001], [0.0001, 1.0]]])
    a = np.array([[0.2, 0.8], [0.5, 0.5]])
    b = np.array([[0.3, 0.7], [0.50005, 0.49995]])
    z, n, err = d.balance(k, a, b)
    assert n > 4096 and err < 1e-8
    np.testing.assert_allclose(z[0], 0, atol=1e-12)
    np.testing.assert_allclose(np.exp(z[1]) @ b[1], 1, rtol=1e-8)
    np.testing.assert_allclose(a[1] @ np.exp(z[1]), 1, rtol=1e-8)


def test_factorization_and_search(api):
    d, Search = api
    keys = [("a",), ("b",), ("c",), ("a", "a"), ("a", "b"), ("b", "c")]
    vocab = [
        [(), (1, 0, 0), (1, 1, 0), (1, 0, 0, 0)],
        [(), (1, 0, 0), (1, 1, 0)],
        [(), (0, 0, 0), (1, 0, 0)],
        [(), ((0, 1, 0),)],
        [(), ((0, 0, 0),)],
        [(), ((1, 0, 1),)],
    ]
    s = Search(keys, vocab)
    f = d.Forest(
        s, {"states": [[-1, 1, 2], [-1, 1, 2], [-1, 0, 1]], "edges": [[0, 1], [1, 2]]}
    )
    rng = np.random.default_rng(128)
    z = rng.normal(size=(4, len(s.ind)))
    k = np.exp(rng.normal(size=(4, 18)))
    marg = f.marginals(z)
    lifts, _ = f.scale(k, marg)
    valid = []
    for combo in itertools.product(*(range(len(v)) for v in vocab)):
        ids = s.offsets[:-1] + list(combo)
        value = np.asarray(s.A[:, ids].sum(axis=1)).ravel()
        if np.all(value <= s.hi) and np.all(value >= s.lo):
            valid.append(ids)
    assert len(valid) > 4
    for j, (u, r) in enumerate(zip(z, lifts, strict=True)):
        distribution = np.einsum(
            "i,j,k,ij,jk->ijk", *(m[j] for m in marg), *np.exp(r.reshape(2, 3, 3))
        )
        for t in range(3):
            np.testing.assert_allclose(
                distribution.sum(axis=tuple(x for x in range(3) if x != t)),
                marg[t][j],
                rtol=1e-7,
            )
        np.testing.assert_allclose(marg[0][j][1], softmax(u[:4])[[1, 3]].sum())
        base = max(valid, key=lambda ids: u[ids].sum())
        for q in (r, np.zeros_like(r)):

            def score(ids, u=u, q=q):
                return u[ids].sum() + q[f.selected(ids)].sum()

            v = f.solve(u, q, base)
            ids = s.offsets[:-1] + v["picks"]
            assert abs(score(ids) - max(map(score, valid))) < 1e-7
            assert np.any(q) or np.array_equal(ids, base)
