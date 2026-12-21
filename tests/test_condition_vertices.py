from types import SimpleNamespace

import numpy as np
import pytest

from experiments.structure import condition_vertices as s


def panel(a, b):
    vals = [a, b]
    return SimpleNamespace(edge=lambda k: SimpleNamespace(length=lambda: vals[k[1]]))


def test_self_join_sums_both_derivatives():
    h = [panel(100, 90), panel(90, 100)]
    op = ["seam_equal", ["a", 0], ["a", 1]]
    a, b = s.system(h, {"a": 0}, [op])
    np.testing.assert_allclose(a[:, 0], [-20, 20])
    np.testing.assert_allclose(b, [10, -10])
    assert s.weights(a, b) == [0.5]


def test_direction_and_ease():
    h = [panel(120, 100), panel(200, 100)]
    g = ["gather", ["a", 0], ["b", 1], 2]
    e = ["ease", ["a", 0], ["b", 1], 0.5]
    assert 0.98 < s.weights(*s.system(h, {"a": 0, "b": 1}, [g]))[0] <= 1
    assert s.weights(*s.system(h, {"a": 0, "b": 1}, [e]))[0] < 0.38


def test_only_vertices_can_change():
    p = {"name": "p", "verts": [[3, 4]], "edges": ["l"]}
    q = {**p, "verts": [[6, 7]]}
    raw = [{"panels": [v], "stitches": []} for v in (p, q)]
    assert s.combine(raw, [0.5])["panels"][0]["verts"] == [[4.5, 5.5]]
    q["edges"] = ["q"]
    with pytest.raises(ValueError):
        s.combine(raw, [0.5])
