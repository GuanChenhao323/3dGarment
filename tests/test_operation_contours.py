import numpy as np

from experiments.structure.operation_contours import centered, estimate, key, labels


def test_labels():
    g = {
        "meta": {"n_panels": 2, "n_stitches": 2},
        "panels": [
            {"name": "s", "edges": [0, 0, 0, 0]},
            {"name": "a", "edges": [0, 0, 0]},
        ],
        "stitches": [[["s", 0], ["s", 2], 1], [["a", 2], ["s", 3], 0]],
    }
    a = labels(g, [["ease", 0, 0.1], ["gather", 1, 1.5]])
    assert a == {"s": (1, -1, 2, 3), "a": (-1, -1, 4)}
    b = labels(g, [["ease", 1, 0.2], 0])
    assert b["s"] == (2, -1, 1, 0)
    assert key("s", a["s"]) == key("s", b["s"])


def test_mix():
    base = np.array([[0.0, 0.0], [4.0, 0.0], [0.0, 4.0]])
    coords = np.stack([centered(base), centered(2 * base + 100)])
    w = np.array([0, 1, -1])
    order = np.array([1, 0])
    x = (np.arange(2), np.stack([w, [0, 2, -1]]), coords)
    a, ids = estimate(x, order, w, base)
    assert ids == [1, 0]
    np.testing.assert_allclose(a, base + 0.1 * centered(base))
    b, _ = estimate(x, order, None, base)
    np.testing.assert_allclose(b, base + 0.25 * centered(base))
    c, _ = estimate(x, order, w, base + 20)
    np.testing.assert_allclose(c, a + 20)
    assert estimate(None, order, w, base)[0] is base
    np.testing.assert_allclose(estimate(x, order, w.copy(), base)[0], a)
