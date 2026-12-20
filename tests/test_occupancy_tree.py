import itertools

import numpy as np
from plan_occupancy_tree import Cover, Search, evidence, forest


def test_representatives():
    x = np.array([[0, 1, 0, 0, 1, 0], [1, 0, 1, 1, 1, 1], [0, 1, 0, 1, 1, 1]])
    keys = [("a",), ("b",), ("c",), ("a", "d"), ("d",), ("a", "a")]
    nodes, pairs = forest(x, keys)
    assert nodes.tolist() == [0, 3]
    assert pairs.tolist() == [[0, 3]]
    assert np.allclose(
        evidence(x, pairs)[0],
        np.log(np.array([[0.3, 0.3], [0.1, 0.3]]) / np.outer([0.6, 0.4], [0.4, 0.6])),
    )


def test_exact_optimum():
    keys = [("a",), ("b",), ("c",), ("a", "b"), ("a", "c")]
    mask = (1, 0, 0)
    opt = ((0, 0, 0),)
    d = Search(
        keys,
        [
            [(), mask, (1, 1, 0)],
            [(), mask],
            [(), mask],
            [(), opt],
            [(), opt, ((1, 0, 0),)],
        ],
    )
    pairs = np.array([[0, 1], [1, 2], [0, 3], [2, 4]])
    cover = Cover(d, pairs)
    options = []
    for picks in itertools.product(*(range(len(v)) for v in d.vocab)):
        t = np.zeros(len(d.groups))
        t[d.offsets[:-1] + picks] = 1
        if np.all(d.A @ t >= d.lo) and np.all(d.A @ t <= d.hi):
            options.append(picks)
    assert len(options) == 3
    rng = np.random.default_rng(1212)
    for _ in range(40):
        z = rng.normal(size=len(d.groups))
        w = rng.normal(size=(len(pairs), 2, 2))
        u = rng.normal(size=len(keys))

        def score(p, w=w, u=u, z=z):
            active = (np.array(p) > 0).astype(int)
            a, b = active[pairs].T
            return (
                z[d.offsets[:-1] + p].sum()
                + w[np.arange(len(w)), a, b].sum()
                + u @ active
            )

        v = cover.solve(z, w, u, options[0])
        assert tuple(v["picks"]) == max(options, key=score)
        assert np.isclose(v["gain"], score(v["picks"]) - score(options[0]))
