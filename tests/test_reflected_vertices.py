import numpy as np

from experiments.structure.reflected_vertices import correction, links, reflect


def test_centers_pair_order_clipping_and_equivariance():
    x = np.array([[0.0, 0.0], [3, 1], [5, 4]])
    y = np.array([[5.0, 7.0], [12, 8], [2, 14]])
    a, b = correction(x, y)
    np.testing.assert_allclose(a.mean(0), x.mean(0))
    np.testing.assert_allclose(b.mean(0), y.mean(0))
    np.testing.assert_allclose(reflect(b), a - a.mean(0), atol=1e-8)
    u, v = correction(100 * x, 100 * y)
    assert np.isclose(np.max(abs(u - 100 * x).sum(1)), 10)
    np.testing.assert_allclose(correction(100 * y, 100 * x), (v, u))
    np.testing.assert_allclose(correction(a, b), (a, b), atol=1e-8)


def test_controls_spend_equal_counts_and_skip_arcs():
    def panel(scale, kind="line"):
        return {
            "verts": [[0, 0], [scale, 0], [scale, 1], [0, 1]],
            "edges": [[kind]] * 4,
        }

    panels = [panel(i) for i in (1, 5, 3, 1)] + [panel(4, "arc")]
    _, skip, p = links(
        panels, "abcde", {("b", "c", 4): (-1, -9), ("a", "e", 4): (-1, -9)}
    )
    assert p["learned"] == [(1, 2)] and skip == 1
    assert len(p["near"]) == 1
    assert all(4 not in ij for ij in p["near"])
