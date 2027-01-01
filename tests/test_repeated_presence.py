import numpy as np

from experiments.structure import repeated_presence as p


def test_repeats_constants_and_complements():
    keys = [("a",), ("b",), ("a", "a"), ("a", "b"), ("c",), ("d",)]
    x = np.array([[1, 1, 1, 0, 1, 1], [0, 0, 0, 1, 1, 1]], dtype=bool)
    groups, w, b = p.group_slots(x, keys)
    assert groups == [[0, 1, 2], [3], [4], [5]]
    np.testing.assert_allclose(w, [1 / 3, 1 / 3, 1 / 3, 1, 1, 1])
    for k in range(3):
        idx = [i for i, t in enumerate(keys) if p.kind(t) == k]
        assert sorted(w[idx]) == sorted(b[idx])


def test_presence_changes_only_odds():
    keys = [("a",), ("b",), ("a", "b")]
    s = p.dec.Search(
        keys,
        [
            [(), (1, 0, 0), (1, 1, 0)],
            [(), (1, 0, 0), (1, 1, 0)],
            [(), ((0, 0, 0),), ((0, 0, 0), (1, 1, 0))],
        ],
    )
    w = np.array([0.5, 1, 0.5])
    z = np.arange(18.0).reshape(2, -1)
    odds, v = p.rescore(s, z, w, w)
    new, _ = p.rescore(s, v["presence"], w, w)
    np.testing.assert_allclose(new, odds * w)
    np.testing.assert_allclose(v["presence"][:, 2::3] - v["presence"][:, 1::3], 1.0)
    np.testing.assert_allclose(
        v["whole"][:, 2::3] - v["whole"][:, 1::3], np.tile(w, (2, 1))
    )
