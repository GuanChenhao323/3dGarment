import numpy as np

from experiments.structure import related_panel_shapes as study


def test_swap_preserves_marginal_estimate():
    z = np.random.default_rng(7).normal(size=(32, 8))
    x = np.hstack((z, z))
    q = np.r_[np.ones(8), -np.ones(8)]
    scores = study.update(x, q, 8)
    # A common nonzero sample mean can shift both halves together.
    np.testing.assert_allclose(scores["joint"][:8], scores["joint"][8:], atol=1e-10)
    variance = 0.05**2 * np.square(z).sum(1).mean() / 4
    cov = np.cov(z.T)
    expected = variance * np.linalg.solve(2 * cov + variance * np.eye(8), z.mean(0))
    np.testing.assert_allclose(scores["joint"][:8], expected, atol=1e-10)
    assert np.linalg.norm(scores["separate"]) > 3
    y = study.update(np.hstack((z, z[::-1])), q, 8)
    assert np.allclose(scores["separate"], y["separate"])
    assert not np.allclose(scores["joint"], scores["shuffled"])
    for k, v in study.update(x * 15, q * 15, 8).items():
        assert np.allclose(v, scores[k] * 15)


def test_centering_and_keys():
    a = np.array([[0.0, 0.0], [10.0, 10.0], [0.0, 10.0]])
    assert np.allclose(study.centered(a), study.centered(a + 20))
    g = {
        "meta": {},
        "panels": [
            {"name": p, "verts": a.tolist(), "edges": [["line"]] * 3}
            for p in ("x", "y")
        ],
        "stitches": [[["x", 1], ["y", 0], 1]],
    }
    assert study.keys(g, ["front", "back"]) == [
        ("front", (0, 1, 0)),
        ("back", (1, 0, 0)),
    ]
    q = study.modified(g, {"0": (a + 3).tolist()})
    assert q["stitches"] == g["stitches"] and q["panels"][1] == g["panels"][1]
    assert q["panels"][0]["verts"] != g["panels"][0]["verts"]
