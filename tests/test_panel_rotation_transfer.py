import numpy as np
import pytest

from experiments.structure import panel_rotation_transfer as p


def test_angle_sign_and_radius():
    x = np.array([[1, 0], [0, 2], [-1, 0]])
    y = np.array([[0, 1], [-2, 0], [0, -1]])
    t = p.fit(x, y)
    assert t == pytest.approx(np.pi / 2)
    assert np.allclose(p.rotate(x, t), y)
    assert p.fit(x * 0, y) == 0
    assert p.fit(np.empty((0, 2)), np.empty((0, 2))) == 0
    for radius in (1, 20, 100, 500):
        z = radius * np.stack(
            [np.cos(np.arange(1000)), np.sin(np.arange(1000))], axis=1
        )
        for a in (t, -t, 0, np.pi):
            r = p.rotate(z, p.clamp(a, radius))
            assert abs(z - r).sum(1).max() <= 10 + 1e-9
            assert np.allclose(np.linalg.norm(r, axis=1), radius)


def test_distinguish_panel_edge_and_flip():
    v = {"a": [0, 1], "b": [0, 1], "c": [0]}
    links = [(("a", 0), ("b", 0), 1), (("a", 1), ("c", 0), 0)]
    a = p.graph.port_system(v, links)
    panels = {k: k for k in v}
    edges = {k: k for k in a[2]}
    assert p.check(a, a, panels, edges) == {
        "signed": 1,
        "complete": 1,
        "panel": 1,
        "hits": 2,
    }
    assert p.check(a, a, panels, {})["panel"] == 1
    assert p.check(a, a, {"a": "b", "b": "a", "c": "c"}, {})["panel"] == 0
    b = p.graph.port_system(v, [(*links[0][:2], 0), links[1]])
    assert p.check(a, b, panels, edges) == {
        "signed": 0,
        "complete": 1,
        "panel": 0,
        "hits": 2,
    }
