import numpy as np

from experiments.structure import regional_panels as r


def test_same_family_under_renaming_and_distinct_null():
    raw = {
        ("a", ((1, "b", 1, 0, 0),)): [0],
        ("b", ((1, "a", 1, 0, 0),)): [0],
        ("c", ((1, "d", 1, 1, 0),)): [1],
        ("d", ((1, "c", 1, 1, 0),)): [1],
        ("a", ((1, "", 0, 0, 0),)): [2],
    }
    labels, keys = r.labels(raw, [0, 1, 2])
    assert keys[0] == keys[1] != keys[2]
    assert len(set(labels["a"])) == 3


def test_no_family_leak_and_matching_sizes():
    keys = list("aaabbcdefghii")
    v = r.split(keys)
    assert sorted(v["random"]) == sorted(v["group"])
    k = np.eye(len(keys)) + 0.1
    w = r.crossfit(k, v["group"])
    assert np.allclose(w.sum(axis=1), 1)
    for i, a in enumerate(keys):
        for j, b in enumerate(keys):
            if a == b:
                assert w[i, j] == 0


def test_simplex_matches_exhaustive_grid_bound():
    rng = np.random.default_rng(10)
    for _ in range(5):
        w = [rng.normal(size=(7, 7)) for _ in range(3)]
        t = rng.integers(3, size=7)
        g = r.gram(w, t)
        y = np.eye(int(max(t)) + 1)[t]
        m = np.stack([(a @ y - y).ravel() for a in w])
        assert np.allclose(g, m @ m.T)
        best = r.simplex(g)
        assert np.isclose(best.sum(), 1) and min(best) >= 0
        grid = (
            np.array([[i, j, 100 - i - j] for i in range(101) for j in range(101 - i)])
            / 100
        )

        def loss(a, mat=g):
            return ((a @ mat) * a + (a - [1, 0, 0]) ** 2).sum(axis=-1)

        assert loss(best) <= min(loss(grid)) + 1e-10
    assert np.allclose(r.simplex(np.zeros((3, 3))), [1, 0, 0])


def test_mixture_is_per_slot_and_shift_keeps_panels_together():
    opts = [("a", None), ("b", None)]
    fits = [np.arange(8).reshape(4, 2) + i for i in range(3)]
    blend = {
        "global": {"a": [1, 0, 0], "b": [1, 0, 0]},
        "group": {"a": [0, 1, 0], "b": [0, 0, 1]},
    }
    scores = r.combine(opts, fits, blend)
    assert np.array_equal(scores["group"], fits[0] + [1, 2])
    assert np.array_equal(scores["shift"], np.roll(scores["group"], 2, axis=0))
    assert np.array_equal(scores["global"], fits[0])
