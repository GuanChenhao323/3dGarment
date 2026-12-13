from types import SimpleNamespace

import numpy as np
from probe_drape_support import Support, boundary


def test_vertical_attachment_releases_and_ignores_sewn_edges():
    mesh = SimpleNamespace(
        stitch_refs=[(("a", 0), ("b", 1), 1)],
        edge_vertices={("a", 0): [0, 1, 2], ("a", 1): [2, 3, 4], ("b", 1): [5, 6, 7]},
    )
    assert boundary(mesh).tolist() == [2, 3, 4]
    filt = Support(boundary(mesh), 2)
    x = np.zeros((8, 3))
    x[:, 1] = [2, 2, 1, 0.985, 0.95, 2, 2, 2]
    for _ in range(80):
        assert filt.accept(x) is x
    assert filt.chosen.tolist() == [2, 3]
    for _ in range(200):
        y = filt.accept(x - 0.1)
        np.testing.assert_allclose(y[[2, 3], 1], x[[2, 3], 1])
        np.testing.assert_allclose(y[:, 0], -0.1)
        assert y[4, 1] == x[4, 1] - 0.1
    np.testing.assert_allclose(filt.accept(x - 0.1), x - 0.1)
