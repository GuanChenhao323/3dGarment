import numpy as np
from local_shape_prior import catalog, revise, shrink, transformed, unit


def sample(t):
    return {
        "meta": {},
        "panels": [
            {"name": "q", "verts": [[0, 0], [t, 0], [2, 1], [0, 2]], "edges": [[0]] * 4}
        ],
        "stitches": [[["q", 0], ["q", 2], False]],
    }


def test_threshold_and_direction():
    x = sample(3.0)
    op = [["ease", 0, 0.05]]
    tables = catalog((sample(1.0), op) for _ in range(7))
    assert revise(x, op, tables)[1] == {"none": 1}
    tables = catalog((sample(1.0), op) for _ in range(8))
    out, c = revise(x, [0], tables)
    assert out["geometry"] == out["role"] and c == {"geometry": 1}
    z, c = revise(x, op, tables)
    assert c == {"role": 1}
    assert z["role"] != x
    for obj in z.values():
        a, b = [np.array(g["panels"][0]["verts"]) for g in (obj, x)]
        np.testing.assert_allclose(a.mean(0), b.mean(0))
        np.testing.assert_allclose(unit(a)[1], unit(b)[1])
    shifted, _ = revise(transformed(x), op, tables)
    for m, g in z.items():
        np.testing.assert_allclose(
            transformed(g)["panels"][0]["verts"],
            shifted[m]["panels"][0]["verts"],
            atol=1e-10,
        )


def test_closed_form_matches_eigenvalues():
    rng = np.random.default_rng(12)
    bank = rng.normal(size=(12, 1, 5, 2))
    x = bank[:, 0].reshape(12, -1)
    q = rng.normal(size=(5, 2))
    values, vectors = np.linalg.eigh(np.cov(x.T))
    mean = x.mean(0)
    w = values / (values + 0.05**2)
    np.testing.assert_allclose(
        shrink(q, bank).ravel(),
        mean + vectors @ (w * (vectors.T @ (q.ravel() - mean))),
        atol=1e-10,
    )
