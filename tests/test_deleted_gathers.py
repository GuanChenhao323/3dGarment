"""Contrast the fast reader with explicit refitting and direct checks."""

import numpy as np

from experiments.structure import deleted_gathers as g


def test_deleted_against_individual_refits():
    rng = np.random.default_rng(23)
    x = rng.normal(size=(19, 8))
    k = x @ x.T
    t = rng.uniform(1.1, 3, 18)
    full = g.Smooth(k[:-1, :-1], t)
    w, p, f, d = full.predict(k[-1, :-1])
    assert np.isclose(w.sum(), 1)
    assert np.isclose(p, np.exp(w @ np.log(t)))
    for i in range(18):
        keep = np.delete(np.arange(18), i)
        local = g.Smooth(k[np.ix_(keep, keep)], t[keep])
        check = local.predict(k[-1, keep])[1] * t[i] / local.predict(k[i, keep])[1]
        assert np.isclose(d[i], check, atol=1e-10, rtol=1e-10)
        assert np.isclose(f[i], p * t[i] / full.predict(k[i, :-1])[1])


def test_interval_signed_and_unsigned_votes():
    rng = np.random.default_rng(23)
    grid = np.arange(1100, 3001) / 1000
    t = np.r_[rng.uniform(0.2, 4.0, 80), 1.5, 1.5, 2.0, 2.0, 2.0]
    length = np.r_[rng.uniform(1, 500, 80), 0.0, 150.0, 300.0, 200.0, 30.0]
    direct = (np.abs(grid[:, None] - t) * length / t <= 3).astype(int)
    for w in (None, rng.normal(size=len(t))):
        actual = g.score(grid, t, length, w)
        assert np.allclose(
            actual, direct.sum(1) if w is None else direct @ w, atol=1e-11, rtol=0
        )
    assert g.pick(np.array([1.25, 1.5, 1.75]), np.array([2.0, 0.0, 2.0]), 1.5) == 1.25


def test_exchanging_queries_preserves_controls_and_exchanges_deleted():
    rng = np.random.default_rng(24)
    x = rng.normal(size=(66, 8))
    k = x @ x.T
    t = np.linspace(1.1, 2.8, 64)
    reader = g.Readout(k[:64, :64], t, np.full(64, 160.0), t, t[31])
    a = reader.predict(k[64, :64], k[65, :64])
    b = reader.predict(k[65, :64], k[64, :64])
    for m in ("frequency", "original"):
        assert a[m] == b[m]
    assert a["deleted"] == b["shift"] and b["deleted"] == a["shift"]
    assert all(v in t for v in a.values())
