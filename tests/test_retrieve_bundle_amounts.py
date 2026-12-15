import numpy as np
from bundle_amount_support import measure
from retrieve_bundle_amounts import prepare, weights, window


def test_design_weight():
    z = prepare([(7, 1.1), (7, 1.1), (3, 2.0)])
    sim = np.arange(10.0)
    w = weights(z, sim)
    np.testing.assert_allclose(w, [0.5, 0.5, (1 + 1 / 8) ** -2])
    assert window(2.0, 0, 150.0, z, sim)[:2] == (1.1, 2.0)


def test_window_matches_exhaustive_search():
    rng = np.random.default_rng(152)
    for offset in (0, 1):
        for _ in range(20):
            old = 1.6 if not offset else 0.08
            z = prepare(
                list(
                    zip(
                        rng.integers(0, 23, 45),
                        rng.uniform(1.1, 3.0, 45)
                        if not offset
                        else rng.uniform(0.01, 0.28, 45),
                        strict=True,
                    )
                )
            )
            sim = rng.normal(size=23)
            length = rng.uniform(5, 500)
            actual = window(old, offset, length, z, sim)
            t = z[3]
            for q, w in zip(
                actual,
                (weights(z, sim), z[2], weights(z, np.roll(sim, 1))),
                strict=True,
            ):
                grid = np.unique(np.append(t, old))
                hits = np.array(
                    [w[np.abs(p - t) * length / (t + offset) <= 3].sum() for p in grid]
                )
                ok = grid[hits >= hits.max() - 1e-9]
                assert q == ok[np.argmin(abs(ok - old))]


def test_vector_vs_independent():
    sites = {i: ("gather", 1.5, 100.0, {1.5, 2.0}, {1.5, 2.0}, 2.0) for i in (1, 2)}
    z, _ = measure(sites, [(1, {1: 1.5, 2: 2.0}), (2, {1: 2.0, 2: 1.5})])
    assert not z["vector"] and z["vector_site"] and z["local"] and not z["model"]
