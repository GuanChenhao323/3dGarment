import numpy as np
import pytest

from experiments.structure.conditional_image_amount import (
    Bank,
    describe,
    estimate,
    nearest,
)


def test_direct_residual_fit():
    rng = np.random.default_rng(12)
    g, x, y, q, img = [rng.normal(size=s) for s in ((9, 4), (9, 12), (9,), (4,), (12,))]
    raw, vis, shift = estimate(g, x, y, q, img)

    def regress(a, v, t):
        c = a - a.mean(0)
        theta = np.linalg.solve(c.T @ c + np.eye(c.shape[1]), c.T @ (v - v.mean(0)))
        return v.mean(0) + (t - a.mean(0)) @ theta

    assert raw == pytest.approx(regress(g, y, q))
    u = (x - regress(g, x, g)) / np.sqrt(12)
    query = (img - regress(g, x, q)) / np.sqrt(12)
    z = y - regress(g, y, g)
    assert vis == pytest.approx(raw + regress(u, z, query))
    assert shift == pytest.approx(raw + regress(np.roll(u, 4, axis=0), z, query))


def test_fallback_and_support():
    examples = [("k", np.ones(3), i // 2, np.log(1.3)) for i in range(14)]
    bank = Bank(examples, np.zeros((7, 4)))
    n, z = bank.query("k", np.ones(3), np.zeros(4), 1.8)
    assert n == 7 and z == pytest.approx([1.8, 1.1, 1.3, 1.8, 1.8, 1.8])
    assert bank.query("b", np.ones(3), np.zeros(4), 1.8)[0] == 0
    assert nearest(np.array([[3], [1], [5]]), [0, 0, 2], np.array([0])).tolist() == [
        1,
        2,
    ]


def test_missing_visual_signal():
    x = np.ones((12, 20))
    v = estimate(np.eye(12), x, np.linspace(0, 1, 12), np.zeros(12), np.zeros(20))
    np.testing.assert_allclose(v, v[0])


def test_direction():
    f = (None, [(3, 1, "ctx")], np.arange(12).reshape(1, 2, 6), [3, 8])
    key, z = describe(f, 0, 1)
    assert key == ("ctx", 0) and z.tolist() == [
        6,
        7,
        8,
        9,
        10,
        11,
        0,
        1,
        2,
        3,
        4,
        5,
        3,
        8,
    ]
