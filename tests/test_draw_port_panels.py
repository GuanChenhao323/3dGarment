import numpy as np

from experiments.structure import draw_port_panels as m


def test_roundtrip():
    p = {
        "name": "a",
        "verts": [[0, 0], [10, 0], [12, 17], [-2, 17]],
        "edges": [["line"], ["quad", [1, 2]], ["arc", -4], ["cubic", [0, 2], [-1, 1]]],
        "place": [-20, 10, 140, 180, -90, 45],
    }
    types = tuple(e[0] for e in p["edges"])
    assert m.unpack("a", types, m.pack(p)) == p


def test_bind_role_to_local_edge():
    obj = {
        "panels": [{"name": p, "edges": [["line"]] * 2} for p in ("a", "b")],
        "stitches": [[["b", 0], ["a", 0], 0]],
        "relations": [["gather", 0, 1.2]],
    }
    v = m.contexts(obj)
    assert v["b"][0][1] == 3 and v["a"][0][1] == 4
    obj["relations"][0][1] = 1
    w = m.contexts(obj)
    rows = [v["a"], w["a"]]
    assert np.allclose(m.kernel(rows, 2, False), 1)
    assert np.allclose(m.kernel(rows, 2, True), [[1, 0.5], [0.5, 1]])


def test_profile_intercept():
    rng = np.random.default_rng(32)
    z = rng.normal(size=(13, 4))
    y = rng.normal(size=(9, 5))
    k = z @ z.T
    v = m.regress(k[:9], y, 9)
    w = m.model.image.weights(k, np.arange(9), np.arange(9, 13))
    assert np.allclose(v, w @ y)
    assert np.allclose(m.regress(k[:9], y + 17, 9), v + 17)
    assert np.allclose(m.regress(k[:1], y[:1], 1), y[:1])
